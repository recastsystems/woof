"""Write tests/fixtures/fast_physics_columns.npz: real columns for the fast physics tests.

    python tools/fast_physics_columns.py WRFOUT OUT.npz [SIZE]

From one history file of a forecast (the fixture: the plain 3 km case, 200 x 160 x 49 at 39N
98W, mp_physics 8, valid 2026-12-03 15Z), the SIZE x SIZE window (default 32) holding the most
column condensate, as the (nz, ny, nx) binary32 fields a microphysics call takes: dry potential
temperature, the six mixing ratios, density, Exner function, pressure and layer depth.
"""
from __future__ import annotations

import sys

import numpy as np


def main(path: str, out: str, size: int = 32) -> None:
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        def var(name):
            return np.asarray(nc.variables[name][0], np.float64)
        p = var("P") + var("PB")
        theta_m = var("T") + 300.0
        qv = np.maximum(var("QVAPOR"), 0.0)
        theta = theta_m / (1.0 + 1.61 * qv) if int(getattr(nc, "USE_THETA_M", 0)) else theta_m
        phi = var("PH") + var("PHB")
        q = {name: np.maximum(var(key), 0.0) for name, key in (
            ("qc", "QCLOUD"), ("qr", "QRAIN"), ("qi", "QICE"), ("qs", "QSNOW"), ("qg", "QGRAUP"))}
    pii = (p / 1.0e5) ** (287.0 / 1004.0)
    temperature = theta * pii
    rho = p / (287.0 * temperature * (1.0 + 0.608 * qv))
    dz = (phi[1:] - phi[:-1]) / 9.81
    condensate = sum(q.values()).sum(axis=0)
    nz, ny, nx = p.shape
    best, where = -1.0, (0, 0)
    for j in range(0, ny - size + 1, size // 2):
        for i in range(0, nx - size + 1, size // 2):
            total = float(condensate[j:j + size, i:i + size].sum())
            if total > best:
                best, where = total, (j, i)
    j, i = where
    window = (slice(None), slice(j, j + size), slice(i, i + size))
    fields = dict(theta=theta, qv=qv, rho=rho, pii=pii, pressure=p, dz=dz, **q)
    np.savez_compressed(out, **{k: np.ascontiguousarray(v[window], dtype=np.float32)
                                for k, v in fields.items()},
                        window=np.array([j, i, size], np.int32))
    print(f"{out}: window j={j} i={i} size={size}, column condensate {best:.4g} kg/kg summed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]))

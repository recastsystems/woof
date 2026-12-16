"""Check the ice mass to ice number response at 15 km column count.

Run with the analytical TEMPO option and fast numerics enabled. Check one
25 second call in each mode. A mixed dot test can hide large errors in
a small cross derivative. Compare both the scalar products and the
projections in all columns before summation.
"""

import hashlib
import json

import cupy as cp
import numpy as np

from woof_rda.engines.fourdvar.inner_loop_model import (
    SPECIES,
    SmoothZeroTapeTempoPhase2,
    ZeroTapeTempoPhase2WithPhy,
)


def columns(nz, n):
    u = cp.linspace(-1, 1, n, dtype="f")[None, :]
    z = cp.arange(nz, dtype="f")[:, None]
    faces = cp.arange(nz + 1, dtype="f")[:, None]
    warm = 1 + 0.28 * u
    inputs = (
        293 + 1.5 * u + 1.46 * z + 0.012 * z * z,
        (97300 + u * 2000) * cp.exp(-0.039 * z),
        faces * (292 + 6 * u),
        (0.4 + 0.3 * u) * cp.exp(-((faces - 16) / 10) ** 2),
    )
    species = {
        "qv": (0.012 + 0.001 * u) * cp.exp(-z * 0.127),
        "qc": 1.7e-4 * warm * cp.exp(-((z - 8) / 4) ** 2),
        "qr": 9e-5 * warm * cp.exp(-((z - 5) / 6) ** 2),
        "qi": 1.3e-5 * warm * cp.exp(-((z - 25) / 6) ** 2),
        "qs": 4.5e-5 * warm * cp.exp(-((z - 21) / 5) ** 2),
        "qg": 7e-6 * warm * cp.exp(-((z - 17) / 5) ** 2),
        "ni": 2e5 * warm * cp.exp(-((z - 25) / 6) ** 2),
        "nr": 1.4e4 * warm * cp.exp(-((z - 5) / 6) ** 2),
    }
    dx = species["qi"] * np.float32(-0.04) * (1 + 0.07 * u)
    dy = np.float32(2e-6) * ((1 + 0.1 * u) + 0.11 * cp.sin(z * 0.7))
    return inputs, species, dx, dy


def check(runtime=None):
    nz, n = 59, 94592
    print(cp.cuda.runtime.getDeviceProperties(0)["name"], cp.__version__, n, nz)
    raw = ZeroTapeTempoPhase2WithPhy(nz, 25.0, runtime=runtime)
    assert raw.n_sub == 1
    smooth = SmoothZeroTapeTempoPhase2(raw, q_scale=5e-6, smooth_clamp=True)
    inputs, species, dx, dy = columns(nz, n)
    failures = []
    for mode, op in (("smooth", smooth), ("raw", raw)):
        rec = op.forward(*inputs, species, keep_for_ad=True)
        base = rec.get("base_rec", rec)
        tape, _ = base["calls"][0]
        tangent = cp.zeros_like(tape["x_in"])
        dq = dx
        if op is smooth:
            # Only the input gate is on the path from qi to ni.
            ratio = (species["qi"] / np.float32(op.q_scale_by_species["qi"])) ** 3
            dq = (ratio * (ratio + 4) / (1 + ratio) ** 2) * dx
        tangent[4 + SPECIES.index("qi")] = dq
        tl = raw.tw.tl(dict(tape, nout=9 * nz + 6), tangent)
        dni = tl[: 9 * nz].reshape(9, nz, n)[1 + SPECIES.index("ni")]
        zero = cp.zeros_like(dx)
        seed = {s: dy if s == "ni" else zero for s in SPECIES}
        adj = op.ad(rec, zero, seed)["species"]["qi"]
        a = cp.sum(dni * dy, axis=0, dtype="d")
        b = cp.sum(cp.multiply(adj, dx, dtype="d"), axis=0, dtype="d")
        left, right = float(a.sum()), float(b.sum())
        norm = max(float(cp.linalg.norm(a)), float(cp.linalg.norm(b)))
        assert norm > 0 and max(abs(left), abs(right)) > 0
        dot = abs(left - right) / max(abs(left), abs(right))
        error = float(cp.linalg.norm(a - b)) / norm
        digest = hashlib.sha256()
        for field in [rec["theta"], *(rec["species"][s] for s in SPECIES)]:
            digest.update(cp.asnumpy(field))
        print(json.dumps(dict(mode=mode, tl=left, ad=right, dot=dot,
                              column_error=error, forward=digest.hexdigest()), allow_nan=False))
        if not (dot < 1e-6 and error < 1e-6):
            failures.append(mode)
        del rec, base, tape, tangent, tl, dni, adj
    assert not failures, failures


if __name__ == "__main__":
    check()

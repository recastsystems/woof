"""Probe the compiled model's atmospheric boundary transpose on padded states.

Runs the production array methods on the CPU. Only atmospheric padding and
the first two real entries carry seeds. The surface clamp is independent.
"""

import hashlib
from types import SimpleNamespace

import numpy as np
from woof_rda.engines.fourdvar.inner_physics_model import (
    InnerPhysicsCompiledHrrrv5Model as Model,
)


def check(clamp):
    n, e, k = (94592, 284904, 59) if clamp else (163842, 491520, 59)
    m = Model.__new__(Model)
    m.config_apply_lbcs = clamp
    m.cell_keep_d = np.ones(n + 1, dtype="f")
    m.edge_keep_d = np.ones(e + 1, dtype="f")
    for mask in (m.cell_keep_d, m.edge_keep_d):
        mask[-1] = 0
        if clamp:
            mask[1] = 0
    m.bdy_cell_idx_d = np.flatnonzero(m.cell_keep_d == 0)
    m.bdy_edge_idx_d = np.flatnonzero(m.edge_keep_d == 0)
    shapes = dict(
        rho=(k, n + 1),
        rho_theta=(k, n + 1),
        rho_u=(k, e + 1),
        rho_w=(k + 1, n + 1),
        scalars=(8, k, n + 1),
    )

    def boundary(level):
        return {
            name: np.full((*s[:-1], 2), level, dtype="f") for name, s in shapes.items()
        }

    m.bdy_series = [(0.0, boundary(2)), (900.0, boundary(6))] if clamp else None
    cols = [0, 1, -1]
    direction = np.array([1.0, -1.0, 5.0], dtype="f")
    seed = np.array([2.0, 1.0, 3.0], dtype="f")

    def fields(vec):
        out = {name: np.zeros(s, dtype="f") for name, s in shapes.items()}
        for v in out.values():
            v[..., cols] = vec
        return out

    def sample(h):
        x = fields(h * direction)
        m.dycore = SimpleNamespace(
            atmosphere=SimpleNamespace(state=SimpleNamespace(**x))
        )
        m._apply_lbc_clamp_inplace(225.0)
        m.dycore = None
        return {key: v[..., cols] for key, v in x.items()}

    p, q = sample(1), sample(-1)
    seeds = fields(seed)
    for key in ("tskin", "tsoil"):
        seeds[key] = np.ones(n + 1, dtype="f")
    adj = m.mask_cotangent_lbc(seeds)
    print("cells edges levels", n, e, k, "clamp", clamp)
    errors = []
    for key in shapes:
        lhs = np.sum((p[key] - q[key]) * 0.5 * seed, dtype="d")
        rhs = np.sum(direction * adj[key][..., cols], dtype="d")
        expected = np.array([2, 0, 0] if clamp else seed, dtype="f")
        ok = lhs == rhs and lhs != 0 and np.all(adj[key][..., cols] == expected)
        print(
            key,
            hashlib.sha256(p[key].tobytes() + q[key].tobytes()).hexdigest(),
            lhs,
            rhs,
            abs(lhs - rhs) / max(abs(lhs), abs(rhs)),
        )
        if not ok:
            errors.append(key)
    for key in ("tskin", "tsoil"):
        np.testing.assert_array_equal(adj[key], m.cell_keep_d)
    assert not errors, errors


if __name__ == "__main__":
    check(True)
    check(False)

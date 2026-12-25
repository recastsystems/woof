"""The control has the spread its recipe names (opt-in: a stage's ``true_spread`` block; experimental, off by default).

A control increment is sigma * S v, with S a smoothing and v independent numbers of variance one.  Its spread at a point
is sigma * sqrt(diag(S S^T)), the root of the sum of the squared weights, and not sigma.  The plain averages of the storm
part leave 0.12 of sigma at the ground and 0.09 above it, the 240 km part 0.02: a recipe that names 1.3 g/kg of vapour
had 0.16, and a report moved the analysis by as much less.  Here every part is multiplied by
N = 1 / sqrt(diag(S S^T)), in the control-to-state map and in its adjoint, so sigma is the spread.

    stage2_storm:
      ctrl_sigma: {u: ..., th: ..., qv: ...}          # the storm part (some 3 to 10 km), now the spread itself
      true_spread:
        parts:                                         # the larger parts, each with its own distance and depth
        - {distance_km: 50, depth_m: 1000, u: 1.5, v: 1.5, th: 1.0, qv: 0.0008}
        - {distance_km: 240, depth_m: 1000, u: 1.5, v: 1.5, th: 0.6, qv: 0.0015}

A spread or a depth is a number or a list of [height above ground in m, value].  depth_m is one for all four fields, or a
mapping {u: ..., v: ..., th: ..., qv: ...}: by day an error in vapour reaches higher than one in temperature or wind.  The
squares of all parts add up to the square of the background's error.  With the block, sigma_syn_*, w_syn_uv and w_syn_tq are not used.

Two shapes still act on top of the named spreads: vapour's is multiplied by qv_shape (0.8 at 5 km, 0.4 at 7 km, 0.1 at
9 km in a summer column), rain's by qr_shape.  And all eight entries of ctrl_sigma become true spreads, w and the
hydrometeors too: with the numbers of a recipe without the block, w acts 8 to 11 times as strongly and rain, snow and
graupel 4.5 to 6 times.  A recipe with the block names all eight on purpose.

N is exact in the vertical and for the parts on a coarse grid.  For the averages over neighbouring cells it is the mean
square of smoothed random signs, one sign per cell, level and draw made from the cell's global number, so any number of
cards finds the same N.  At the lateral boundary N stays that of a regular hexagonal mesh: the taper there is meant.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

FIELDS = ("u", "v", "th", "qv")
DRAWS = 48                       # times 59 levels: 2,800 signs a cell, N to about 1.5 %


def true_spread_settings(stage: Mapping[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The parts of a stage's true_spread block, checked; None when the stage has no such block."""
    block = stage.get("true_spread")
    if block is None:
        return None
    if not isinstance(block, Mapping) or set(block) != {"parts"} or not isinstance(block["parts"], list) or not block["parts"]:
        raise ValueError("true_spread needs a list 'parts' and nothing else")
    out = []
    for part in block["parts"]:
        want = {"distance_km", "depth_m", *FIELDS}
        if not isinstance(part, Mapping) or set(part) != want:
            raise ValueError(f"true_spread: a part has exactly the keys {', '.join(sorted(want))}, got {part!r}")
        if isinstance(part["distance_km"], bool) or not isinstance(part["distance_km"], (int, float)) or not part["distance_km"] > 0:
            raise ValueError(f"true_spread: distance_km must be above 0, got {part['distance_km']!r}")
        for depth in depths(part):
            if not by_height(depth, np.linspace(0.0, 40000.0, 4001)).min() > 0:
                raise ValueError(f"true_spread: depth_m must be above 0, got {part['depth_m']!r}")
        for key in FIELDS:
            by_height(part[key], np.zeros(1))
        out.append(dict(part))
    return out


def depths(part: Mapping[str, Any]) -> List[Any]:
    """The depth of u, v, theta and vapour in a part: one for all, or its own for each."""
    depth = part["depth_m"]
    if not isinstance(depth, Mapping):
        return [depth] * len(FIELDS)
    if set(depth) != set(FIELDS):
        raise ValueError(f"true_spread: depth_m by field has exactly the keys {', '.join(FIELDS)}, got {depth!r}")
    return [depth[k] for k in FIELDS]


def by_height(value: Any, z_m: np.ndarray) -> np.ndarray:
    """A number, or [[height, value], ...] read linearly at the heights z_m (constant beyond both ends)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, list)):
        raise ValueError(f"true_spread: a spread is a number or a list of [height, value], got {value!r}")
    try:
        t = np.array([[0.0, value]] if not isinstance(value, list) else value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"true_spread: a spread is a number or a list of [height, value], got {value!r}") from exc
    if t.ndim != 2 or t.shape[1] != 2 or not np.isfinite(t).all() or (t[:, 1] < 0).any() or (np.diff(t[:, 0]) <= 0).any():
        raise ValueError(f"true_spread: heights must rise and spreads be 0 or more, got {value!r}")
    return np.interp(np.asarray(z_m, dtype=np.float64), t[:, 0], t[:, 1])


# ---- the averages over neighbouring cells (MultiScaleMpasB: sum of w * V^kv H^kh V^kv) ----

def vertical_step(nz: int, beta: float) -> np.ndarray:
    """One pass of mpas_sym_diffuse_v_f32 as a matrix."""
    V = np.zeros((nz, nz))
    for k in range(nz):
        near = [j for j in (k - 1, k + 1) if 0 <= j < nz]
        V[k, k] = 1.0 - beta * len(near)
        V[k, near] = beta
    return V


def hexagonal_diagonal(kh: int, alpha: float) -> float:
    """The diagonal of kh passes of mpas_sym_diffuse_h_f32 on an endless mesh of hexagons."""
    if kh > 200:          # the bell curve the passes tend to, within 0.06 %: counted out, 1,440 passes (1 km cells) take minutes
        return float(np.sqrt(3.0) / 2.0 / (np.pi * alpha * kh))
    n = 2 * kh + 3
    x = np.zeros((n, n))
    x[kh + 1, kh + 1] = 1.0
    for _ in range(kh):
        near = sum(np.roll(x, s, a) for s in (1, -1) for a in (0, 1)) + np.roll(np.roll(x, 1, 0), -1, 1) + np.roll(np.roll(x, -1, 0), 1, 1)
        x = (1.0 - alpha) * x + alpha / 6.0 * near
    return float(x[kh + 1, kh + 1])


def _signs(cp: Any, cell: Any, nz: int, draw: int) -> Any:
    """(cells, nz) of -1 and +1 from the cells' global numbers (splitmix64: 64 signs a word)."""
    words = []
    for w in range((nz + 63) // 64):
        x = cell.astype(cp.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64((draw * 1000003 + w * 7919 + 1) * 0xD1342543DE82EF95 % 2 ** 64)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        words.append(x ^ (x >> np.uint64(31)))
    lev = cp.arange(nz, dtype=cp.uint64)
    word = cp.stack(words, axis=1)[:, (lev >> np.uint64(6)).astype(cp.int64)]
    bit = (word >> (lev & np.uint64(63))[None, :]) & np.uint64(1)
    return bit.astype(cp.float32) * np.float32(2.0) - np.float32(1.0)


def gain_of_averages(B: Any, cells: Any = None, draws: int = DRAWS) -> Any:
    """N (cells, levels) of a MultiScaleMpasB, or of its many-card form (then ``cells`` are the global numbers of its own cells)."""
    import cupy as cp

    scales = [s for s in B.scales if s[0] != 0.0]
    n_cells = int(getattr(B.geom, "nOwnedCells", B.geom.nCells))
    nz = int(B.geom.nVert)
    cells = cp.arange(n_cells) if cells is None else cp.asarray(cells)[:n_cells]
    one = [B.like(((1.0, int(kh), 0),)) for _, kh, _ in scales]
    pairs = [(a, b) for a in range(len(scales)) for b in range(a, len(scales))]
    h = {p: cp.zeros(n_cells, dtype=cp.float64) for p in pairs}
    for d in range(draws):
        z = _signs(cp, cells, nz, d)
        y = [o.apply_sqrt(z) for o in one]
        for a, b in pairs:
            h[a, b] += cp.sum((y[a] * y[b]).astype(cp.float64), axis=1)
    V = vertical_step(nz, B.beta_v)
    var = cp.zeros((n_cells, nz), dtype=cp.float64)
    regular = np.zeros(nz)
    for a, b in pairs:
        (wa, ha, va), (wb, hb, vb) = scales[a], scales[b]
        w = float(wa) * float(wb) * (1.0 if a == b else 2.0)
        up = np.diag(np.linalg.matrix_power(V, 2 * int(va) + 2 * int(vb)))
        var += w * h[a, b][:, None] / (draws * nz) * cp.asarray(up)[None, :]
        regular += w * hexagonal_diagonal(int(ha) + int(hb), B.alpha_h) * up
    return (1.0 / cp.sqrt(cp.maximum(var, 0.9 * cp.asarray(regular)[None, :]))).astype(cp.float32)


class ScaledAverages:
    """N S and its transpose S N for a self-adjoint S (MultiScaleMpasB)."""

    def __init__(self, B: Any, cells: Any = None) -> None:
        self.B, self.N = B, gain_of_averages(B, cells)

    def apply_sqrt(self, x: Any) -> Any:
        return self.B.apply_sqrt(x) * self.N

    def apply_sqrt_t(self, x: Any) -> Any:
        return self.B.apply_sqrt(x * self.N)


# ---- the larger parts, on coarse grids ----

def depth_matrix(z_m: np.ndarray, depth_m: Any) -> np.ndarray:
    """The symmetric root of the vertical correlation exp(-d^2 / 2), d the distance of two levels counted in depths
    (depth_m is a number or a list by height): S S^T is that correlation however uneven the levels are."""
    z = np.asarray(z_m, dtype=np.float64)
    fine = np.linspace(0.0, max(1.0, float(z.max())), 4001)
    per_m = 1.0 / by_height(depth_m, fine)
    zeta = np.interp(z, fine, np.concatenate([[0.0], np.cumsum(0.5 * (per_m[1:] + per_m[:-1]) * np.diff(fine))]))
    w, E = np.linalg.eigh(np.exp(-0.5 * (zeta[:, None] - zeta[None, :]) ** 2))
    return (E * np.sqrt(np.maximum(w, 0.0))) @ E.T


def bilinear_variance(G: np.ndarray, i0: np.ndarray, w1: np.ndarray) -> np.ndarray:
    """Variance of G v read between the points i0 and i0 + 1 with weight w1 on the second."""
    C = np.asarray(G, dtype=np.float64) @ np.asarray(G, dtype=np.float64).T
    i0, w1 = np.asarray(i0), np.asarray(w1, dtype=np.float64)
    return (1 - w1) ** 2 * C[i0, i0] + 2 * w1 * (1 - w1) * C[i0, i0 + 1] + w1 ** 2 * C[i0 + 1, i0 + 1]


class LargeParts:
    """Several coarse-grid parts as one: field j (0 u, 1 v, 2 theta, 3 vapour) = sum of sigma_part,j(z) * N * S_part v_part."""

    def __init__(self, make: Any, parts: Sequence[Mapping[str, Any]], z_m: np.ndarray, z_cells: Optional[np.ndarray] = None) -> None:
        """make(dx_km, corr_km) gives a SynopticCoarseB on this mesh; z_m is one column of heights above ground (column_heights),
        for the depth; z_cells (cells, levels) are each cell's own, for the spread. The model's levels lie closer over high
        ground: read at one column's heights a spread given by height was up to 10 % off at 2,000 m and 32 % at 3,265 m."""
        import cupy as cp

        self.items = []
        z_m = np.asarray(z_m, dtype=np.float64)
        for part in parts:
            corr = float(part["distance_km"])
            B = make(min(25.0, corr / 4.0), corr)
            by_field = []                                    # one B per field: they differ in Gz only and share all else
            for depth in depths(part):
                own = copy.copy(B)
                own.Gz = cp.asarray(depth_matrix(z_m, depth).astype(np.float32))
                by_field.append(own)
            across = (bilinear_variance(cp.asnumpy(B.Gy), cp.asnumpy(B.iy0_d), cp.asnumpy(B.wy1_d))
                      * bilinear_variance(cp.asnumpy(B.Gx), cp.asnumpy(B.ix0_d), cp.asnumpy(B.wx1_d)))
            up = [(cp.asnumpy(b.Gz).astype(np.float64) ** 2).sum(axis=1) for b in by_field]
            n_h = cp.asarray((1.0 / np.sqrt(across)).astype(np.float32))[:, None]
            heights = lambda value: z_m[None, :] if z_cells is None or not isinstance(value, list) else z_cells
            # these wait in main memory and come to the card for their field: twelve of them are 0.32 GiB on 120,000 cells
            sig = [(by_height(part[k], heights(part[k])) / np.sqrt(up[j])).astype(np.float32) for j, k in enumerate(FIELDS)]
            self.items.append((by_field, n_h, sig))
        self.coarse_size = int(sum(B[0].coarse_size for B, _, _ in self.items))

    def fwd(self, v: Any, j: int) -> Any:
        import cupy as cp

        out, a = None, 0
        for B, n_h, sig in self.items:
            x = B[j].fwd(v[a:a + B[j].coarse_size]) * n_h * cp.asarray(sig[j])
            out = x if out is None else out + x
            a += B[j].coarse_size
        return out

    def adj(self, x: Any, j: int) -> Any:
        import cupy as cp

        return cp.concatenate([B[j].adj(cp.ascontiguousarray(x * n_h * cp.asarray(sig[j]))).ravel() for B, n_h, sig in self.items])


def column_heights(z_agl: Any) -> np.ndarray:
    """One column of heights above ground for the whole mesh: that of the cell in the middle, half of the cells having thicker layers."""
    z = np.asarray(z_agl, dtype=np.float64)
    return z[middle_cell(z[:, z.shape[1] // 2])]


def middle_cell(height: np.ndarray) -> int:
    return int(np.argsort(height, kind="stable")[(height.size - 1) // 2])


def column_of_all_ranks(comm: Any, z_agl: Any, own: np.ndarray) -> np.ndarray:
    """column_heights when the cells are split: the rank that owns the middle cell gives its column to all."""
    z, own = np.asarray(z_agl, dtype=np.float64), np.asarray(own, dtype=np.int64)
    level = np.zeros(int(comm.allreduce_sum_f64(np.array([float(own.size)]))[0]))
    level[own] = z[: own.size, z.shape[1] // 2]
    here = np.flatnonzero(own == middle_cell(np.asarray(comm.allreduce_sum_f64(level))))
    return np.asarray(comm.allreduce_sum_f64(z[here[0]] if here.size else np.zeros(z.shape[1])), dtype=np.float64)


def refuse_global_mesh() -> None:
    from woof_rda.errors import RefusedInputError

    raise RefusedInputError(
        "true_spread is built for limited areas on a latitude-longitude grid; this mesh is global, or its area crosses 180 "
        "degrees or reaches high latitudes, and its large-scale part has no true scaling yet: leave the block out")


def true_spread_pair(stage1: Mapping[str, Any], stage2: Mapping[str, Any]) -> Tuple[Any, Any]:
    return true_spread_settings(stage1), true_spread_settings(stage2)

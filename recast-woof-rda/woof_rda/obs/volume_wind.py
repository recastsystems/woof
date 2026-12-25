"""Clean radial winds of one WSR-88D volume, unfolded with the wind found in the volume itself.

A radar measures speed only up to a limit (the Nyquist velocity); what is faster comes back folded, off by a whole number of
times twice that limit. To unfold it one needs a guess of the wind. HRRR's is good over the United States, except where a storm
line has made its own wind; without it the reader's own fit (``fit_vad_background``) put 25 to 46 % of the gates of two radars on
the wrong side on 15 March 2025. Here the guess comes from the volume.

How it is found. A guess can be scored without unfolding anything: the mean of cos(pi (speed - guess) / limit) is 1 when the
guess is right, whatever the folds. The sweeps of a volume have different limits, which tells the true wind from one that is a
fold off, but not in every layer. So several first guesses are made, each is improved by unfolding with it and fitting the wind
again (a wind for each 500 m that may change across the area), and the one is taken whose unfolded speeds lie closest to one
smooth wind and whose sweeps agree with the sweeps above them. A model wind, if there is one, is one more first guess.

On 70 volumes (100 million gates, tornadoes, storm lines, winter storms, mountains) held against the unfolded winds of the
Weather Service's own Level III, 0.14 % of the gates were more than 10 m/s off without any model wind and 0.11 % with HRRR as one
more guess; the reader with HRRR had 0.71 %, without it 4.39 %. The weakest volume, a storm line over the Lincoln, Illinois,
radar on 16 July 2024, has 4.3 %.

Which gates are used, besides the reader's own: echo under 5 dBZ by day (insects and dust drift with the wind), very turbulent
gates inside echo of 35 dBZ or more (the core of a tornado), and rain 3 to 10 km from the radar. Birds are taken out on nights of
migration by the radar's own dual polarisation, box by box, with no model wind needed; that also takes some insects.

Experimental and off by default: ``build_multi_radar_3d_obs(..., radar_winds="volume")``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import radar_3d_obs_builder as rb
from .level2_decoder import DecodedRadarData
from .radar_birds import flying

LAYER_M = 500.0
N_LAYERS = 30
REACH_M = 230e3
Layers = Tuple[np.ndarray, np.ndarray]        # heights over the antenna; u, v and their change per 100 km east and north: u, v, ux, uy, vx, vy

WHY_READER, WHY_WEAK_BY_DAY, WHY_CORE, WHY_BIRD, WHY_NEAR = 1, 2, 4, 8, 16      # why a gate is used; 8: a bird, taken out


@dataclass
class VolumeWinds:
    """``speeds``: per sweep (by ``id``) the unfolded speed (m/s) of every gate to 230 km, NaN where none is given."""
    speeds: Dict[int, np.ndarray] = field(default_factory=dict)
    why: Dict[int, np.ndarray] = field(default_factory=dict)
    layers: Optional[Layers] = None
    wind: Optional[rb.WindBackground3D] = None
    facts: Dict[str, Any] = field(default_factory=dict)


# ---- the gates --------------------------------------------------------------------------------------------------------------

def _gates(dec: DecodedRadarData, weak: bool, core: bool) -> List[Dict[str, Any]]:
    """The wind sweeps of a volume and the gates of each that may be used."""
    out: List[Dict[str, Any]] = []
    for sw in dec.sweeps:
        if "VEL" not in sw.moments or sw.n_radials < 24 or not -1.0 < sw.elev_deg_mean <= 20.0:
            continue
        nyq_med = float(np.nanmedian(sw.nyquist_ms))
        if not nyq_med >= 10.0:
            continue
        vel = sw.moments["VEL"]
        ng = vel.data.shape[1]
        r = vel.first_gate_m + np.arange(ng, dtype=np.float32) * vel.gate_step_m
        g1 = int((r <= REACH_M).sum())
        raw, r = vel.data[:, :g1], r[:g1]
        lat, lon, h, ground_range, el = rb.beam_geometry_43earth(sw.site_lat, sw.site_lon, sw.site_alt_m, sw.az_deg, sw.el_deg, r)

        def moment(key, half):
            if half is None:
                return None
            return rb._resample_moment_to_target(half.moments[key], half.az_deg, sw.az_deg, vel.first_gate_m, vel.gate_step_m, ng)[:, :g1]

        dbz = moment("REF", sw if "REF" in sw.moments else None)
        width = moment("SW", sw if "SW" in sw.moments else None)
        rho = moment("RHO", rb._sweep_with("RHO", sw, dec.sweeps))
        on_ground = rb._ground_of(sw).data[:, :g1] > 0.5
        clear = rb.over_the_ground(rb.hill_angle(dec.icao, sw.az_deg, r), sw.el_deg, h.shape)
        ok = clear & np.isfinite(raw) & ~vel.range_folded[:, :g1] & ~on_ground
        near = ok & (r[None, :] < 10000.0) & (r[None, :] >= 3000.0)
        ok = ok & (r[None, :] >= 10000.0)
        none = np.zeros(ok.shape, dtype=bool)
        wide = none if width is None else np.isfinite(width) & (width > 10.0)
        low = none if rho is None or dbz is None else np.isfinite(rho) & (rho < 0.70) & (dbz < 30.0)
        faint = none if dbz is None else ~(dbz >= 5.0)
        use = rb._speckle_filter_3x3(ok & ~wide & ~low & ~faint, min_neighbors=2)
        why = use.astype(np.uint8) * np.uint8(WHY_READER)
        use = use.copy()

        def also(mask, code):
            why[mask] = code
            use[mask] = True

        if weak and dbz is not None:
            also(rb._speckle_filter_3x3(ok & faint & ~wide, min_neighbors=4) & ~use, WHY_WEAK_BY_DAY)
        if core and dbz is not None:
            also(ok & wide & (dbz >= 35.0) & ~use, WHY_CORE)
            if rho is not None:
                also(rb._speckle_filter_3x3(near & (dbz >= 20.0) & (rho >= 0.9) & (~wide | (dbz >= 35.0)), min_neighbors=3), WHY_NEAR)
        az = np.radians(rb.azimuth_at_gate(sw.site_lat, sw.site_lon, sw.az_deg[:, None], lat, lon))
        c = np.cos(el)
        nyq = np.where(np.isfinite(sw.nyquist_ms) & (sw.nyquist_ms > 0), sw.nyquist_ms, nyq_med).astype(np.float32)
        out.append(dict(
            id=id(sw), n_gates=ng, raw=raw, ok=use, why=why, nyq=nyq, two=2 * nyq[:, None], az=sw.az_deg, el=sw.el_deg, r=r, t=sw.timestamps_utc,
            sa=(np.sin(az) * c).astype(np.float32), ca=(np.cos(az) * c).astype(np.float32), ground_range=ground_range,
            x=(ground_range * np.sin(az) / 1e5).astype(np.float32), y=(ground_range * np.cos(az) / 1e5).astype(np.float32),
            z=(h - sw.site_alt_m).astype(np.float32), lat=lat, lon=lon, dbz=dbz, rho=rho))
    return out


# ---- the wind of the volume -------------------------------------------------------------------------------------------------

def _gather(S, far: float, near: float = 10e3):
    """The gates the fits use, in one row: directions, place (100 km), height over the antenna, limit, speed."""
    A: List[List[np.ndarray]] = [[] for _ in range(7)]
    for d in S:
        k = d["ok"] & (d["ground_range"] > near) & (d["ground_range"] < far)
        for L, q in zip(A, (d["sa"], d["ca"], d["x"], d["y"], d["z"], np.broadcast_to(d["nyq"][:, None], k.shape), d["raw"])):
            L.append(q[k])
        d["in_fit"] = k
    return [np.concatenate(q).astype(np.float32) for q in A]


def _by_layer(z: np.ndarray, n: int):
    k = np.floor(z / LAYER_M).astype(int)
    order = np.argsort(k, kind="stable")
    cut = np.searchsorted(k[order], np.arange(n + 1))
    return [order[a:b] for a, b in zip(cut, cut[1:])]


def _sectors(sa, ca) -> int:
    return np.unique(((np.degrees(np.arctan2(sa, ca)) % 360.0) // 30).astype(int)).size


def _basis(sa, ca, x, y):
    return np.stack([sa, ca, sa * x, sa * y, ca * x, ca * y], 1).astype(float)


def _search(S, sample: int = 2500, best: int = 6, shear: float = 0.012, seed: int = 1) -> Optional[Layers]:
    """Fold-free search: in every layer the winds with the highest score, then the one way up through the layers that scores
    best with the least jump between them."""
    sa, ca, _x, _y, z, ny, v = _gather(S, 100e3)
    U = np.arange(-72, 73, 3.0)
    G = np.stack([q.ravel() for q in np.meshgrid(U, U, indexing="ij")])
    G = G[:, np.hypot(*G) <= 78]
    fine = np.arange(-3, 3.1, 0.75)
    F = np.stack([q.ravel() for q in np.meshgrid(fine, fine)])
    rng = np.random.default_rng(seed)
    found = []
    for j, i in enumerate(_by_layer(z, N_LAYERS)):
        if i.size < 200 or np.unique(np.degrees(np.arctan2(sa[i], ca[i])) // 30).size < 5:
            continue
        i = rng.choice(i, min(i.size, sample), replace=False)
        w = np.pi / ny[i]

        def score(c):
            return np.cos((v[i] * w)[None] - c[0][:, None].astype(np.float32) * (sa[i] * w)[None]
                          - c[1][:, None].astype(np.float32) * (ca[i] * w)[None]).mean(1)

        s, got = score(G), []
        for _ in range(best):
            a = int(s.argmax())
            if got and s[a] < got[0][0] - 0.35:
                break
            c = G[:, a, None] + F
            t = score(c)
            b = int(t.argmax())
            got.append((float(t[b]), c[:, b]))
            s = np.where(np.hypot(G[0] - G[0, a], G[1] - G[1, a]) < 9, -9, s)
        found.append((j, got))
    if not found:
        return None
    cost, back = [np.array([-g[0] for g in found[0][1]])], []
    for (j0, a), (j1, b) in zip(found, found[1:]):
        D = np.array([[np.hypot(*(p[1] - q[1])) for p in a] for q in b]) / (j1 - j0) ** 0.5
        T = cost[-1][None] + shear * np.minimum(D, 60)
        back.append(T.argmin(1))
        cost.append(T.min(1) + np.array([-g[0] for g in b]))
    k = int(cost[-1].argmin())
    way = [k]
    for b in back[::-1]:
        k = int(b[k])
        way.append(k)
    P = np.zeros((len(found), 6))
    P[:, :2] = [c[1][q][1] for c, q in zip(found, way[::-1])]
    return np.array([(c[0] + 0.5) * LAYER_M for c in found]), P


def _grow(all_gates, L: Layers, keep: float = 0.1) -> Layers:
    """From the layers the search knows, up and down one at a time: the wind of the layer before chooses the folds of the next one,
    which is fitted with a pull towards it."""
    sa, ca, x, y, z, ny, v = all_gates
    rows = _by_layer(z, N_LAYERS)
    Q = {int(a // LAYER_M): p.copy() for a, p in zip(*L)}

    def one(j, was):
        i = rows[j]
        if i.size < 100:
            return was
        if i.size > 20000:
            i = i[:: i.size // 20000 + 1]
        A, two, p = _basis(sa[i], ca[i], x[i], y[i]), 2 * ny[i], was
        R = np.diag([keep * i.size] * 2 + [0.05 * i.size] * 4)
        for _ in range(3):
            q = v[i] + two * np.rint((A @ p - v[i]) / two)
            use = np.abs(q - A @ p) <= 15
            if use.sum() < 50:
                return was
            p = np.linalg.solve(A[use].T @ A[use] + R, A[use].T @ q[use] + R[:, :2] @ was[:2])
        return p

    lo, hi = min(Q), max(Q)
    for j in range(hi + 1, N_LAYERS):
        Q[j] = one(j, Q[j - 1])
    for j in range(lo - 1, -1, -1):
        Q[j] = one(j, Q[j + 1])
    for j in range(lo, hi + 1):
        if j not in Q:
            Q[j] = one(j, Q[j - 1])
    J = sorted(Q)
    return np.array([(j + 0.5) * LAYER_M for j in J]), np.array([Q[j] for j in J])


def _fit(S, all_gates, V) -> Optional[Layers]:
    """One wind a layer through unfolded speeds, changing linearly over the area; speeds far from it are left out in turn."""
    sa, ca, x, y, z, _, _ = all_gates
    b = np.concatenate([q[d["in_fit"]] for d, q in zip(S, V)])
    Z, P = [], []
    for j, i in enumerate(_by_layer(z, N_LAYERS)):
        if i.size < 300:
            continue
        if i.size > 40000:
            i = i[:: i.size // 40000 + 1]
        A, q = _basis(sa[i], ca[i], x[i], y[i]), b[i].astype(float)
        if _sectors(sa[i], ca[i]) < 5:
            continue
        R = np.diag([1e-3, 1e-3] + [0.02 * i.size] * 4)
        use = np.ones(i.size, dtype=bool)
        for lim in (25.0, 15.0, 12.0, 10.0):
            s = np.linalg.solve(A[use].T @ A[use] + R, A[use].T @ q[use])
            use = np.abs(q - A @ s) <= lim
            if use.sum() < 200:
                break
        else:
            if np.hypot(s[0], s[1]) < 95 and use.mean() > 0.5:
                Z.append((j + 0.5) * LAYER_M)
                P.append(s)
    return (np.array(Z), np.array(P)) if Z else None


def radial(L: Layers, d) -> np.ndarray:
    """The fitted wind along the beam at every gate of a sweep."""
    Z, P = L
    T = np.arange(0, 2 * N_LAYERS) * LAYER_M / 2
    q = np.stack([np.interp(T, Z, P[:, c]) for c in range(6)], 0).astype(np.float32)
    q = q[:, np.clip(np.rint(d["z"] / (LAYER_M / 2)).astype(int), 0, 2 * N_LAYERS - 1)]
    return (q[0] + q[2] * d["x"] + q[3] * d["y"]) * d["sa"] + (q[1] + q[4] * d["x"] + q[5] * d["y"]) * d["ca"]


def _nearest(L: Layers, S):
    return [np.where(d["ok"], d["raw"] + d["two"] * np.rint((radial(L, d) - d["raw"]) / d["two"]), np.nan) for d in S]


def _spread(L: Layers, S, V) -> float:
    a = n = 0
    for d, q in zip(S, V):
        e = np.minimum(np.abs(q - radial(L, d)), 40)[d["ok"]]
        a += float((e * e).sum())
        n += e.size
    return (a / max(n, 1)) ** 0.5


def _above(S, V, a: int, b: int, dz: float = 1000.0) -> np.ndarray:
    """The unfolded speed of sweep ``b`` at the gates of sweep ``a``: same direction, same range, less than ``dz`` apart in height."""
    A, B = S[a], S[b]
    o = np.argsort(B["az"])
    x = B["az"][o]
    X = np.r_[x[-1] - 360, x, x[0] + 360]
    k = np.clip(np.searchsorted(X, A["az"]), 1, len(X) - 1)
    k = k - (A["az"] - X[k - 1] < X[k] - A["az"])
    ray = np.r_[o[-1], o, o[0]][k]
    far = np.abs(X[k] - A["az"]) > 1.5
    j = np.rint((A["r"] - B["r"][0]) / (B["r"][1] - B["r"][0])).astype(int)
    inside = (j >= 0) & (j < len(B["r"]))
    j = np.clip(j, 0, len(B["r"]) - 1)
    q, z = V[b][ray][:, j], B["z"][ray][:, j]
    q = np.where(inside[None] & (np.abs(z - A["z"]) < dz), q, np.nan)
    q[far] = np.nan
    return q


def _upward(S):
    return sorted(range(len(S)), key=lambda i: (float(np.median(S[i]["el"])), float(np.median(S[i]["t"]))))


def _disagree(S, V) -> float:
    """Share of gates more than the limit away from the sweep over them: folds that do not agree in height."""
    q, n, e = _upward(S), 0, 0
    for a, b in zip(q, q[1:]):
        u = _above(S, V, a, b)
        k = np.isfinite(u) & np.isfinite(V[a])
        n += int(k.sum())
        e += int((np.abs(u - V[a])[k] > np.broadcast_to(S[a]["nyq"][:, None], k.shape)[k]).sum())
    return e / max(n, 1)


def _unfold(d, bg) -> np.ndarray:
    return rb._dealias_sweep_vr(d["raw"], d["ok"], bg.astype(np.float32), d["nyq"], d["az"])[0]


def _stack(S, V, L: Layers, down: bool):
    """Each sweep unfolded again with the sweep over it (or under it) as the wind, where there is one, the fitted wind elsewhere."""
    V, q = list(V), _upward(S)
    if down:
        q = q[::-1]
    for b, a in zip(q, q[1:]):
        u = _above(S, V, a, b)
        V[a] = _unfold(S[a], np.where(np.isfinite(u), u, radial(L, S[a])))
    return V


def _bridge(S, V, reach: float = 20e3):
    """Islands of echo behind a gap (the ring of range-folded gates, a break in the rain): each is moved by whole folds so that its
    edge fits the speeds before the gap on the same radials, up to 20 km away, when 7 votes in 10 agree."""
    from scipy.ndimage import label
    out, moved = [], 0
    for d, v in zip(S, V):
        ok, w, nr = np.isfinite(v), v.copy(), v.shape[1]
        lab, n = label(ok, np.ones((3, 3)))
        step = max(1, int(reach / max(1.0, d["r"][1] - d["r"][0])))
        for a, b in zip(lab[0], lab[-1]):                          # the circle closes
            if a and b and a != b:
                lab[lab == b] = a
        size = np.bincount(lab.ravel(), minlength=n + 1)
        size[0] = 0
        big = np.argsort(-size)
        big = big[size[big] >= 200]
        if len(big) < 2:
            out.append(w)
            continue
        done, at, two = lab == big[0], np.arange(nr)[None], np.broadcast_to(d["two"], v.shape)
        for b in big[1:]:
            here = lab == b
            last = np.maximum.accumulate(np.where(done, at, -1), 1)
            nxt = np.minimum.accumulate(np.where(done, at, nr + step)[:, ::-1], 1)[:, ::-1]
            votes = []
            for edge, to in ((here & ~np.roll(here, 1, 1), last), (here & ~np.roll(here, -1, 1), nxt)):
                ri, gi = np.nonzero(edge)
                t = to[ri, gi]
                k = (t >= 0) & (t < nr) & (np.abs(t - gi) <= step)
                votes.append((w[ri[k], t[k]] - w[ri[k], gi[k]]) / two[ri[k], gi[k]])
            q = np.concatenate(votes)
            if q.size >= 20:
                m = int(np.rint(np.median(q)))
                if m and np.mean(np.abs(q - m) < 0.3) >= 0.7:
                    w[here] += m * two[here]
                    moved += int(size[b])
            done |= here
        out.append(w)
    return out, moved


def _solve(S, guesses: Sequence[Tuple[str, Layers]], rounds: int = 5):
    """(wind, unfolded sweeps, facts), or None. A guess from outside is one more first guess, taken only when it does better.

    The search is made every time. Sweeps that agree with each other at 99.8 % of the gates do not prove a model wind right: without
    the search, a wind turned by 60 degrees or reversed left 11 and 6 % of two real scans more than 10 m/s off; with it, eight wrong
    winds on each of eight real scans left 0.08 % at most."""
    L = _search(S)
    everything = _gather(S, REACH_M)
    tries: List[Tuple[float, str, Layers, List[np.ndarray]]] = []

    def add(name, V):
        q = _fit(S, everything, V)
        if q is not None:
            tries.append((_spread(q, S, V) * (1 + 10 * max(_disagree(S, V) - 0.005, 0)), name, q, V))
        return q

    def polish(name, L):
        """Rounds of folding each gate towards the wind and fitting the wind again (cheap), then the whole unfolding."""
        was = None
        for _ in range(rounds):
            q = _fit(S, everything, _nearest(L, S))
            if q is None:
                break
            now, L = q[1][:, :2], q
            if was is not None and len(now) == len(was) and np.abs(now - was).max() < 0.1:
                break
            was = now
        q = add(name, [_unfold(d, radial(L, d)) for d in S])
        if q is not None:
            add(name, [_unfold(d, radial(q, d)) for d in S])

    for name, wind in guesses:
        polish(name, wind)
    if L is not None:
        polish("grown", _grow(everything, L))
        if not tries or _disagree(S, min(tries, key=lambda t: t[0])[3]) > 0.002:
            polish("search", L)
    if not tries:
        return None
    tries.sort(key=lambda t: t[0])
    if _disagree(S, tries[0][3]) > 0.005:      # the sweeps do not agree with each other: let the sweep over or under each one choose
        for _, name, L, V in list(tries[:1]) + [t for t in tries[1:] if t[1] != tries[0][1]][:1]:
            for down in (True, False):
                add(name + (", from the top down" if down else ", from the ground up"), _stack(S, V, L, down))
        tries.sort(key=lambda t: t[0])
    _s, name, _L, V = tries[0]
    joined, moved = _bridge(S, V)
    if moved:
        add(name + ", islands joined", joined)
        tries.sort(key=lambda t: t[0])
    _s, name, L, V = tries[0]
    return L, V, dict(chosen=name, spread=round(_spread(L, S, V), 2), sweeps_disagree=round(100 * _disagree(S, V), 2))


# ---- tight pairs and birds --------------------------------------------------------------------------------------------------

def _tight_pairs(d, v: np.ndarray, jump: float = 25.0) -> Tuple[np.ndarray, int]:
    """Where speeds side by side jump by 25 m/s or more inside echo of 20 dBZ or more (a tornado, a tight rotation), the folds are
    taken along each beam instead, where the speed changes little from gate to gate: once from the near side and once from the far
    side of the place. Folds change only where both ways give the same one, so a front or a border of folds stays as it was."""
    from scipy.ndimage import binary_dilation
    ok = d["ok"] & np.isfinite(v)
    q = np.where(ok, v, np.nan)
    e = np.abs(np.roll(q, -1, 0) - q)
    beside = np.abs((np.roll(d["az"], -1) - d["az"] + 180) % 360 - 180) < 1.6
    e = np.nan_to_num(np.where(beside[:, None], e, 0))
    hot = e >= jump
    if d["dbz"] is not None:
        hot = hot & (d["dbz"] >= 20)
    hot |= np.roll(hot, 1, 0)
    if not hot.any():
        return v, 0
    m = max(1, int(1500 / (d["r"][1] - d["r"][0])))
    hot = binary_dilation(hot, np.ones((3, 2 * m + 1))) & ok
    out, n = v.copy(), 0
    for i in np.flatnonzero(hot.any(1)):
        g = np.flatnonzero(ok[i])
        x, two = q[i, g].astype(float), float(d["two"][i, 0])
        edge = np.flatnonzero(np.diff(np.r_[False, hot[i, g], False].astype(int)))

        def walk(seq, p):
            f = []
            for y in seq:
                k = np.rint((p - y) / two)
                w = y + k * two
                f.append(k)
                p = 0.5 * (p + w) if abs(w - p) < 5 else w
            return np.array(f)

        for a, b in zip(edge[::2], edge[1::2]):
            if a < 3 or len(x) - b < 3:
                continue
            fa, fb = walk(x[a:b], np.median(x[a - 3:a])), walk(x[a:b][::-1], np.median(x[b:b + 3]))[::-1]
            k = np.where(fa == fb, fa, 0)
            if k.any():
                out[i, g[a:b]] += (k * two).astype(out.dtype)
                n += int((k != 0).sum())
    return out, n


def _take_out_birds(S, V, lat: float, lon: float, model: Optional[Layers]) -> int:
    """Boxes of 3 km and 500 m under 3 km in which half the gates or more have a correlation under 0.95 and the mean echo is under 30
    dBZ; a box runs through all sweeps of the volume. Where a model wind is given, a layer of such boxes stays when it moves with
    that wind to 3 m/s (insects do, birds do not)."""
    K, zlin, low, at = [], [], [], []
    for d in S:
        g = d["ok"] & (d["z"] < 3000) & (d["z"] >= 0)
        at.append(g)
        K.append((np.floor((d["lat"][g] - lat) / 0.027).astype(np.int64) + 5000) * 10**8
                 + (np.floor((d["lon"][g] - lon) / 0.033).astype(np.int64) + 5000) * 10**4 + np.floor(d["z"][g] / 500).astype(np.int64))
        zlin.append(np.zeros(g.sum()) if d["dbz"] is None else np.where(np.isfinite(d["dbz"][g]), 10 ** (0.1 * np.nan_to_num(d["dbz"][g])), 0))
        low.append(np.zeros(g.sum()) if d["rho"] is None else ~(d["rho"][g] >= 0.95))
    key = np.concatenate(K)
    _u, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    drop = ((np.bincount(inv, np.concatenate(zlin)) / n < 1000) & (np.bincount(inv, np.concatenate(low).astype(float)) / n >= 0.5))[inv]
    if model is not None:
        X = np.concatenate([np.stack([d["sa"][g], d["ca"][g]], 1) for d, g in zip(S, at)]).astype(float)
        E = np.concatenate([(v - radial(model, d))[g] for d, v, g in zip(S, V, at)]).astype(float)
        layer = key % 100
        for j in range(6):
            q = drop & (layer == j) & np.isfinite(E)
            if q.sum() < 300:
                continue
            for _ in range(2):
                m = np.linalg.solve(X[q].T @ X[q] + np.eye(2), X[q].T @ E[q])
                q = q & (np.abs(E - X @ m) < 12)
            if np.hypot(*m) < 3:
                drop &= layer != j
    i = out = 0
    for d, g in zip(S, at):
        q = np.zeros(g.shape, dtype=bool)
        q[g] = drop[i:i + int(g.sum())]
        i += int(g.sum())
        d["why"][q] |= WHY_BIRD
        d["ok"] &= ~q
        out += int(q.sum())
    return out


# ---- winds in and out, the whole step ---------------------------------------------------------------------------------------

def as_background(L: Layers, dec: DecodedRadarData) -> "rb.WindBackground3D":
    """The wind found, in the reader's own form: exact for the linear change over the area."""
    Z, P = L
    H = np.arange(0.0, 15001.0, 250.0)
    q = [np.interp(H, Z, P[:, c]) for c in range(6)]
    la, lo = dec.site_lat + np.array([-2.5, 0, 2.5]), dec.site_lon + np.array([-3.5, 0, 3.5])
    Y, X = np.meshgrid((la - dec.site_lat) * 1.11195, (lo - dec.site_lon) * 1.11195 * np.cos(np.radians(dec.site_lat)), indexing="ij")

    def f(a, b, c):
        return (a[:, None, None] + b[:, None, None] * X + c[:, None, None] * Y).astype(np.float32)
    return rb.WindBackground3D(dec.site_alt_m + H, la, lo, f(q[0], q[2], q[3]), f(q[1], q[4], q[5]), source="volume")


def as_layers(w: "rb.WindBackground3D", dec: DecodedRadarData) -> Layers:
    """A wind from outside as wind and linear change a layer over this radar."""
    Z = np.arange(250.0, 14750.0, 500.0)
    cosla = np.cos(np.radians(dec.site_lat))

    def at(north, east):
        full = lambda a: np.full(Z.size, a, np.float32)
        return np.array(w.eval_uv(full(dec.site_lat + north / 1.11195), full(dec.site_lon + east / 1.11195 / cosla), (dec.site_alt_m + Z).astype(np.float32)))
    m, e, w_, n, s = at(0, 0), at(0, 1), at(0, -1), at(1, 0), at(-1, 0)
    return Z, np.stack([m[0], m[1], (e[0] - w_[0]) / 2, (n[0] - s[0]) / 2, (e[1] - w_[1]) / 2, (n[1] - s[1]) / 2], 1)


def clean_volume(
    dec: DecodedRadarData,
    model: Optional["rb.WindBackground3D"] = None,
    weak: bool = True,
    core: bool = True,
) -> VolumeWinds:
    """The clean winds of one volume.

    ``model`` is a forecast's wind: one more first guess, and the only thing that can tell insects from birds. A volume without a
    usable gate gives an empty result. A scan that is still running is enough: with its first one, two, four or six wind sweeps
    alone, six volumes of 15 March 2025 gave the speeds of the whole scan at all but 0.0 to 0.3 % of the gates."""
    night = flying(dec.site_lat, dec.site_lon, 0.5 * (dec.min_timestamp_utc + dec.max_timestamp_utc)) if dec.sweeps else False
    S = _gates(dec, weak and not night, core)
    out = VolumeWinds(facts=dict(radar=dec.icao, sweeps=len(S), night_of_migration=bool(night), gates=int(sum(d["ok"].sum() for d in S))))
    if not out.facts["gates"]:
        return out
    guesses = [] if model is None else [("model", as_layers(model, dec))]
    got = _solve(S, guesses)
    if got is None:                            # too few gates to find a wind: unfolded about the first guess there is, or about calm
        V = [_unfold(d, radial(guesses[0][1], d) if guesses else 0 * d["sa"]) for d in S]
        out.facts["chosen"] = f"{guesses[0][0]}, not fitted" if guesses else "none"
    else:
        out.layers, V, facts = got
        out.wind = as_background(out.layers, dec)
        out.facts.update(facts)
    paired = [_tight_pairs(d, v) for d, v in zip(S, V)]
    V = [p[0] for p in paired]
    out.facts["pairs_mended"] = int(sum(p[1] for p in paired))
    out.facts["birds_out"] = _take_out_birds(S, V, dec.site_lat, dec.site_lon, None if model is None else as_layers(model, dec)) if night else 0
    kept = 0
    for d, v in zip(S, V):
        v = np.where(d["ok"] & (np.abs(v) <= 100.0), v, np.nan).astype(np.float32)
        kept += int(np.isfinite(v).sum())
        out.speeds[d["id"]], out.why[d["id"]] = v, d["why"]
    out.facts["kept"] = kept
    return out

"""Motion compensation for archived nest boundaries, before tile windowing."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import itertools
import math
import tempfile
import zlib

import numpy as np

from woof.offline_child import child_condensate as carried

SIDES = ("west", "east", "south", "north")
KEY = "lbc_hydrometeor_envelope_km"


class _SelectTransport(argparse.Action):
    """An explicit linear request must override an opt-in in the child file."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.transport_from_config = False


def add_transport_argument(parser):
    parser.set_defaults(transport_from_config=True)
    parser.add_argument(
        "--child-transport", choices=("linear", "steering", "auto"), default="linear",
        action=_SelectTransport,
        help="Linear by default. Experimental steering follows the wind and "
             "auto traces cores through both frames. Both require zero hold. "
             "Neither met the default criteria with 15-minute frames at 320 m.")


def child_transport(args, path):
    if getattr(args, "transport_from_config", False):
        import tomllib
        from woof.config_authority import read_config_authority
        raw = tomllib.loads(read_config_authority(path).payload.decode())
        return raw.get("run", {}).get("lbc_child_transport", "linear")
    return getattr(args, "child_transport", "linear")


def masses(names):
    from woof.core.moist import WRF_MOIST_ARRAY_SPECIES
    return tuple(n for n in names if n in WRF_MOIST_ARRAY_SPECIES and n != "qv")


@dataclass(frozen=True)
class EdgePlan:
    policy: str
    parent_seconds: float
    dx: float
    dy: float
    envelope_km: float
    divisions: int

    @property
    def step(self):
        return Fraction(self.parent_seconds).limit_denominator(10**6) / self.divisions

    @property
    def seconds(self):
        return float(self.step)

    def record(self):
        return dict(vars(self), key=KEY, interval_seconds=self.seconds)


def edge_plan(cfg, seconds, transport="linear", *, source_mp=None):
    """Resolve the opt-in transport after applying the envelope override."""
    from woof.offline_child import OfflineChildContractError

    seconds = float(seconds)
    divisions = 1
    km = cfg.lbc_hydrometeor_envelope_km
    policy = "fixed" if km else "linear"
    if transport not in ("steering", "linear", "auto"):
        raise OfflineChildContractError(f"unknown child transport {transport!r}")
    if transport == "auto" and seconds > 60 and cfg.moist:
        from woof.offline_transport import sl_divisions
        divisions = sl_divisions(cfg, seconds, source_mp)
        policy = "auto"
    if transport == "steering":
        if km:
            raise OfflineChildContractError(
                "--child-transport steering requires --edge-hold 0 "
                "when the child has a positive envelope")
        if not getattr(cfg, "moist", True):
            raise OfflineChildContractError(
                "--child-transport steering requires a moist child")
        # Keep seams exactly on child steps. Aim to sample motion once per
        # parent donor cell at typical storm speeds. The actual displacement
        # test below uses measured winds, not this scheduling estimate.
        step = Fraction(cfg.dt).limit_denominator(10**6)
        steps = round(seconds / float(step))
        target = max(float(step), min(90., max(30., min(cfg.dx, cfg.dy) / 5.)))
        if seconds > target and steps > 1:
            factors = {i for i in range(1, math.isqrt(steps) + 1) if steps % i == 0}
            factors.update(steps // i for i in tuple(factors))
            divisions = min((i for i in factors if i > 1),
                            key=lambda i: abs(math.log(seconds / i / target)))
            if divisions > 1:
                policy = "steering"
    return EdgePlan(policy, seconds, float(cfg.dx), float(cfg.dy), km, divisions)


def plan_child_edge(cfg, seconds, transport, *, source_mp=None, announce=False):
    """Use the same clock and policy for the reviewed plan and the run."""
    from woof.offline_child import child_edge_plan

    plan = edge_plan(cfg, seconds, transport, source_mp=source_mp)
    summary = child_edge_plan(cfg, plan.parent_seconds,
                              announce=announce, plan=plan)
    summary["child_transport"] = transport
    return plan, summary


def feature_width(signal, minimum):
    """Width in edge columns of each contiguous half-peak component.

    Use the narrowest active mass component at a column. A broad snow
    shield cannot mask a rain core beneath it. Dry columns may receive a
    feature crossing the edge between samples.
    """
    wet = signal > 0.5 * signal.max(axis=-1, keepdims=True)
    index = np.arange(signal.shape[-1])
    left = np.maximum.accumulate(np.where(wet, -1, index), axis=-1)
    right = np.minimum.accumulate(
        np.where(wet, index.size, index)[..., ::-1], axis=-1)[..., ::-1]
    extent = np.where(wet, right-left-1, np.inf).min(axis=0)
    # Give the adjacent dry columns the same threshold for one core
    # width. Otherwise a slow core is both kept and copied past its edge.
    active = np.isfinite(extent)
    lo = np.maximum.accumulate(np.where(active, index, -index.size))
    hi = np.minimum.accumulate(np.where(active, index, 2*index.size)[::-1])[::-1]
    nearest = np.where(index-lo < hi-index, lo, hi)
    width = extent[np.clip(nearest, 0, index.size-1)]
    nearby = (np.abs(nearest-index) <= width) & np.isfinite(width)
    return np.maximum(minimum, np.where(nearby, width, 0))


def _sample(field, x, y, xp):
    """Bilinear samples shared by all levels. Never repeat an exterior donor."""
    ny, nx = field.shape[-2:]
    i = xp.clip(xp.floor(x).astype(xp.int32), 0, nx-2)
    j = xp.clip(xp.floor(y).astype(xp.int32), 0, ny-2)
    a, b = (x-i).astype('f'), (y-j).astype('f')
    inside = (x >= 0) & (x <= nx-1) & (y >= 0) & (y <= ny-1)
    z = ((1-b)*((1-a)*field[..., j, i] + a*field[..., j, i+1])
         + b*((1-a)*field[..., j+1, i] + a*field[..., j+1, i+1]))
    return xp.where(inside, z, 0)


def motion_donor(frame, snapshot, cfg, contract, xp):
    """Keep only the steering flow and transported fields of two frames."""
    from woof.offline_child import (_ParentHistory, _read_record, _scheme_wrf_to_state,
                                     _vertical_coefficients)

    names = carried(cfg, snapshot.fields)
    with _ParentHistory(frame.path) as ds:
        def read(key):
            return xp.asarray(_read_record(ds, key), dtype='f')

        # Pressure-weighted lower and middle troposphere. Average over
        # space as well, so an updraft's near-surface convergence cannot
        # shear a hail shaft away from the cloud and the number moments.
        raw = {k: _read_record(ds, k) for k in ("ZNW", "ZNU", "P_TOP")}
        weights = -np.diff(np.maximum(raw["ZNW"].ravel(), 0.30))
        w = xp.asarray(weights / weights.sum(), dtype='f')[:, None, None]
        u, v = read("U"), read("V")
        scale = read("MAPFAC_M")
        wind = xp.stack([((u[..., 1:]+u[..., :-1])*w).sum(0),
                         ((v[:, 1:]+v[:, :-1])*w).sum(0)]) * (0.5*scale)
        # On a different vertical ladder or after a scheme conversion,
        # advect the already remapped fields on the fine grid.
        if cfg.eta_levels is not None or cfg.mp_physics != contract.source_mp_physics:
            return wind, {n: snapshot.fields[n] for n in names}, False
        coeffs, *_ = _vertical_coefficients(raw, ds)
        mu = read("MU") + read("MUB")
        mass = (xp.asarray(coeffs["c1h"], dtype='f')[:, None, None]*mu
                + xp.asarray(coeffs["c2h"], dtype='f')[:, None, None])
        fields = {n: read(k)*mass for k, n in _scheme_wrf_to_state(cfg.mp_physics).items()
                  if n in names}
    if set(fields) != set(names):
        return wind, {n: snapshot.fields[n] for n in names}, False
    return wind, fields, True


def _strip_coords(placement, side, width, xp):
    ny, nx = placement.child_ny, placement.child_nx
    y, x = xp.indices((ny, width) if side in SIDES[:2] else (width, nx), dtype='f')
    if side == "east":
        x = nx-1-x
    if side == "north":
        y = ny-1-y
    return x, y


def moving_frames(a, b, donors, placement, plan, width, xp):
    """Trace from the edge into both bracketing frames, including the
    parent's exterior halo. Use the same path and weight for every moment.
    """
    wind0, fields0, parent = donors[0]
    wind1, fields1, _ = donors[1]
    ratio = placement.parent_grid_ratio
    flow = xp.concatenate((wind0, wind1))
    # Smooth over the approximate distance travelled in this interval.
    radius = int(min(flow.shape[-2:]) // 2)
    radius = min(radius, math.ceil(10 * plan.parent_seconds / (ratio * min(plan.dx, plan.dy))))
    for axis in (1, 2):
        i = xp.arange(flow.shape[axis])
        lo, hi = xp.maximum(0, i-radius), xp.minimum(i.size, i+radius+1)
        sums = xp.cumsum(xp.pad(flow, [(0, 0) if k != axis else (1, 0)
                                       for k in range(3)]), axis=axis)
        flow = ((sums.take(hi, axis=axis) - sums.take(lo, axis=axis)) /
                (hi-lo).reshape((-1, 1) if axis == 1 else (1, -1))).astype('f')
    geometry = {}
    for side in SIDES:
        x, y = _strip_coords(placement, side, width, xp)
        px = placement.i_parent_start - 1.5 + (x+0.5)/ratio
        py = placement.j_parent_start - 1.5 + (y+0.5)/ratio
        u0, v0, u1, v1 = _sample(flow, px, py, xp)
        u, v = (u0+u1)*0.5, (v0+v1)*0.5
        along = plan.dy if side in SIDES[:2] else plan.dx
        travel = xp.hypot(u, v) * (plan.parent_seconds / along)
        signal = np.stack([s[side][n].max(axis=(0, 2 if side in SIDES[:2] else 1))
                           for s in (a, b) for n in masses(fields0)])
        extent = xp.asarray(feature_width(signal, ratio), dtype='f')
        extent = extent.reshape((-1, 1) if side in SIDES[:2] else (1, -1))
        blend = xp.clip(travel/extent - 1, 0, 1)
        factor = plan.parent_seconds / (ratio if parent else 1)
        geometry[side] = (px if parent else x, py if parent else y,
                          u*(factor/plan.dx), v*(factor/plan.dy), blend,
                          (u1-u0)*(0.5*factor/plan.dx), (v1-v0)*(0.5*factor/plan.dy))
    for k in range(1, plan.divisions):
        t = k/plan.divisions
        result = {}
        for side, (px, py, dx, dy, blend, du, dv) in geometry.items():
            # Integrate the changing steering flow on each part of the
            # trajectory. Both donor coordinates get the same correction.
            x, y = px+t*(1-t)*du, py+t*(1-t)*dv
            out = result[side] = {}
            for n in a[side]:
                linear = (1-t)*a[side][n] + t*b[side][n]
                if n in fields0:
                    before = _sample(xp.asarray(fields0[n]), x-t*dx, y-t*dy, xp)
                    after = _sample(xp.asarray(fields1[n]), x+(1-t)*dx, y+(1-t)*dy, xp)
                    # A quadratic mean is bounded by the two donors and
                    # reduces damping of a core resolved in only one frame.
                    moved = xp.sqrt((1-t)*before**2 + t*after**2)
                    value = (1-blend)*xp.asarray(linear) + blend*moved
                    linear = value if xp is np else value.get()
                out[n] = linear
        yield result


def totals(sides, names):
    from woof.ingest.lateral_bc import _outermost_row
    if not names:
        return np.zeros((0, len(SIDES)))
    return np.array([[np.maximum(0, _outermost_row(sides[s][n], s)).sum(dtype='d')
                      for s in SIDES] for n in names])


def receipt(plan, names, source, served):
    def fraction(a, b):
        return float(a/b) if b > 0 else None

    rows = {n: {s: fraction(v, p) for s, v, p in zip(SIDES, values, parents)}
            for n, values, parents in zip(names, served, source)}
    lost = [f"{n}/{s}" for n, row in rows.items() for s, f in row.items()
            if f is not None and f < 0.05]
    return dict(plan.record(), served_fraction_of_source_by_side=rows,
                served_fraction_of_source={n: fraction(v.sum(), p.sum())
                                           for n, v, p in zip(names, served, source)},
                near_zero=lost)


def compact_interval(before, after, start, end):
    """Round once to the device representation after forming the tendency."""
    from woof.ingest.lateral_bc import BoundaryInterval, FieldBoundary, SideBoundary

    def table(v, w):
        return SideBoundary(np.asarray(v, dtype='f'),
                            np.asarray((w.astype('d') - v)/(end-start), dtype='f'))

    return BoundaryInterval(start, end, {
        n: FieldBoundary(**{s: table(before[s][n], after[s][n]) for s in SIDES})
        for n in sorted(before["west"])}, ring_prepared=True)


class MotionIntervals:
    """Keep original sides and a bounded spool of intermediate condensate.

    Store each intermediate row once. Recreate ordinary linear fields and
    form tendencies only for the interval requested by the boundary clock.
    The spool belongs to this run and has no persistent path.
    """

    validate = None
    _current = None

    def __init__(self, plan, names, *, memory_bytes=256 << 20):
        self.plan = plan
        self.names = names
        self.anchors = []
        self.bounds = []
        self._compressed = tempfile.SpooledTemporaryFile(max_size=memory_bytes)
        self.offsets = {}
        self._digests = {}

    def _offline_setup_cache(self):
        return self._digests

    def __len__(self):
        return len(self.bounds)

    def append(self, frame):
        k = len(self) + 1
        step = Fraction(self.plan.parent_seconds).limit_denominator(10**6) / self.plan.divisions
        self.bounds.append((float((k-1)*step), float(k*step)))
        if k % self.plan.divisions:
            self.offsets[k] = []
            for side in SIDES:
                for name in self.names:
                    value = np.ascontiguousarray(frame[side][name], dtype='f')
                    pos = self._compressed.tell()
                    size = self._compressed.write(zlib.compress(value, 1))
                    self.offsets[k].append((pos, size))

    def _frame(self, k):
        index, sub = divmod(k, self.plan.divisions)
        a = self.anchors[index]
        if not sub:
            return a
        b = self.anchors[index+1]
        t = sub / self.plan.divisions
        chunks = iter(self.offsets[k])
        sides = {}
        for side in SIDES:
            row = sides[side] = {n: (1-t)*v + t*b[side][n] for n, v in a[side].items()
                                 if n not in self.names}
            for name in self.names:
                pos, size = next(chunks)
                self._compressed.seek(pos)
                value = zlib.decompress(self._compressed.read(size))
                row[name] = np.frombuffer(value, 'f').reshape(a[side][name].shape)
        return sides

    def __getitem__(self, k):
        if isinstance(k, slice):
            return tuple(self[i] for i in range(*k.indices(len(self))))
        if k < 0:
            k += len(self)
        if not 0 <= k < len(self):
            raise IndexError(k)
        if self._current is None or self._current[0] != k:
            iv = compact_interval(self._frame(k), self._frame(k+1), *self.bounds[k])
            if self.validate:
                self.validate(iv)
            self._current = k, iv
        return self._current[1]


def prepare_edge(snapshots, contract, placement, cfg, plan, width, backend):
    """Prepare each pair once, before any resident or tiled device attach."""
    from woof.ingest.lateral_bc import extract_lateral_side

    records = []
    prev = donor = None
    xp = np if backend == "cpu" else __import__("cupy")
    for frame, snapshot in zip(contract.frames, snapshots):
        records.append(snapshot.receipt)
        curr = {s: extract_lateral_side(snapshot.fields, s, width) for s in SIDES}
        if prev is None:
            names = carried(cfg, curr["west"])
            source = np.zeros((len(names), len(SIDES)))
            served = np.zeros_like(source)
            intervals = MotionIntervals(plan, names)
        intervals.anchors.append(curr)
        nxt = motion_donor(frame, snapshot, cfg, contract, xp)
        if prev is not None:
            inner = moving_frames(prev, curr, (donor, nxt), placement, plan, width, xp)
            begin, finish = totals(prev, names), totals(curr, names)
            left = begin
            for k, right in enumerate(itertools.chain(inner, (curr,))):
                intervals.append(right)
                start, end = intervals.bounds[-1]
                # Keep the complete archive for continuations. Account
                # only for the portion used by this forecast.
                span = min(end, cfg.run_seconds)-start
                if span <= 0:
                    continue
                w = 0.5*span/plan.seconds
                t = (k+w)/plan.divisions
                source += span*((1-t)*begin + t*finish)
                following = totals(right, names)
                served += span*((1-w)*left + w*following)
                left = following
        prev, donor = curr, nxt
    for anchor in intervals.anchors:
        for fields in anchor.values():
            for array in fields.values():
                array.flags.writeable = False
    intervals.anchors = tuple(intervals.anchors)
    intervals.bounds = tuple(intervals.bounds)
    report = receipt(plan, names, source, served)
    report["motion_table_bytes"] = intervals._compressed.tell()
    return intervals, tuple(records), report

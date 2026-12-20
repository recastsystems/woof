"""Experimental two-way semi-Lagrangian forcing for archived child nests.

Coordinates and displacements below are in *parent* mass cells. Evaluate
the reconstruction only at requested locations, but keep both complete
parent fields until all trajectories through the interval have been served.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import tempfile
import threading
import time

import numpy as np

from woof import offline_child as oc
from woof.offline_edge import SIDES


def sl_divisions(cfg, seconds, source_mp):
    """Return the number of equal, clock-aligned subintervals."""
    if cfg.lbc_hydrometeor_envelope_km:
        raise oc.OfflineChildContractError(
            "auto child transport needs a zero hold. Set lbc_hydrometeor_envelope_km=0 "
            "or use --child-transport linear to retain the requested hold.")
    if cfg.mp_physics != source_mp or cfg.eta_levels is not None:
        raise oc.OfflineChildContractError(
            "Full parent trajectories need the same microphysics and inherited levels. "
            "Converted or vertically remapped fields exist only inside the child. "
            "Use --child-transport linear for these children.")
    # Every intermediate seam has to be representable on the Davies clock.
    dt = Fraction(cfg.dt).limit_denominator(10**6)
    count = Fraction(float(seconds)).limit_denominator(10**6) / dt
    if count.denominator != 1 or dt > 60:
        raise oc.OfflineChildContractError(
            "auto child transport needs whole child steps no longer than 60 s "
            "dividing the parent interval")
    per = next(k for k in range(int(60 // dt), 0, -1) if count.numerator % k == 0)
    return count.numerator // per


def _inside(x, y, shape):
    ny, nx = shape[-2:]
    return (x >= 0) & (x <= nx-1) & (y >= 0) & (y <= ny-1)


def _sample(field, x, y, xp):
    """Convex bilinear interpolation. Unsupported coordinates have zero weight."""
    ny, nx = field.shape[-2:]
    ok = _inside(x, y, field.shape)
    x, y = xp.where(ok, x, 0), xp.where(ok, y, 0)
    i = xp.minimum(x.astype(xp.int32), nx-2)
    j = xp.minimum(y.astype(xp.int32), ny-2)
    a, b = (x-i).astype('f'), (y-j).astype('f')
    value = ((1-b)*((1-a)*field[..., j, i] + a*field[..., j, i+1])
             + b*((1-a)*field[..., j+1, i] + a*field[..., j+1, i+1]))
    return xp.where(ok, value, 0)


def trace(flow, x, y, step, count, xp):
    """Midpoint integration in fractions of a parent frame interval."""
    ok = _inside(x, y, flow.shape)
    for _ in range(count):
        u, v = _sample(flow, x, y, xp)
        mx, my = x + (.5*step)*u, y + (.5*step)*v
        u, v = _sample(flow, mx, my, xp)
        x, y = x + step*u, y + step*v
        ok = ok & _inside(mx, my, flow.shape) & _inside(x, y, flow.shape)
        yield x, y, ok


def _width(active, xp):
    """Length of the connected half-maximum chord along the last axis."""
    idx = xp.arange(active.shape[-1], dtype=xp.int32)

    def run(mask):
        # CuPy does not support maximum.accumulate. Inclusive parallel
        # prefix maximum of the preceding dry index, on the same device.
        stop = xp.where(mask, xp.int32(-1), idx)
        if xp is np:
            return idx - xp.maximum.accumulate(stop, axis=-1)
        stride = 1
        while stride < idx.size:
            stop[..., stride:] = xp.maximum(stop[..., stride:], stop[..., :-stride])
            stride *= 2
        return idx - stop

    return xp.maximum(1, run(active) + run(active[..., ::-1])[..., ::-1] - 1).astype('f')


def displacement_ratio(signal, flow, xp):
    """Largest chi among co-located mass components in either frame.

    On west/east, x is normal and y tangential. On south/north they
    exchange roles, leaving the sum of squares unchanged.
    """
    # Use nearby maxima so a separate strong storm elsewhere in the
    # domain cannot hide a weaker crossing. Ignore dry numerical tails.
    peak = _filters(xp).maximum_filter(signal, size=(1, 17, 17))
    wet = signal > xp.maximum(.5*peak, 1.e-7)
    lx = _width(wet, xp)
    ly = _width(wet.swapaxes(-1, -2), xp).swapaxes(-1, -2)
    return xp.where(wet, xp.hypot(flow[0]/lx, flow[1]/ly), 0).max(axis=0)


def _filters(xp):
    if xp is np:
        from scipy import ndimage
    else:
        from cupyx.scipy import ndimage
    return ndimage


def track(a, b, prior, xp):
    """Register projected storms around a condensate-weighted wind prior.

    Symmetric local least squares on successively finer scales. Solve the
    two horizontal components jointly so elongation in one direction does
    not create a spurious velocity along the storm. Regularization leaves
    unresolved components close to their wind estimate.
    """
    nd = _filters(xp)
    ny, nx = prior.shape[-2:]
    y, x = xp.indices((ny, nx), dtype='f')
    flow = prior.copy()
    # Normalize each mass jointly across time. New and disappearing
    # features retain their amplitude difference.
    peak = xp.maximum(a.max((1, 2)), b.max((1, 2)))[:, None, None]
    a, b = a/xp.maximum(peak, 1.e-7), b/xp.maximum(peak, 1.e-7)

    def blur(f, sigma):
        return nd.gaussian_filter(f, (0., sigma, sigma), mode="nearest")

    for scale in (4., 2., 1.):
        p, q = blur(a, scale), blur(b, scale)
        py, px = xp.gradient(p, axis=(1, 2))
        qy, qx = xp.gradient(q, axis=(1, 2))
        for _ in range(2):
            u, v = .5*flow
            l = _sample(xp.stack((p, px, py)), x-u, y-v, xp)
            r = _sample(xp.stack((q, qx, qy)), x+u, y+v, xp)
            valid = _inside(x-u, y-v, prior.shape) & _inside(x+u, y+v, prior.shape)
            gx, gy = .5*(l[1:]+r[1:])
            delta = l[0]-r[0]
            terms = xp.stack((gx*gx, gy*gy, gx*gy, gx*delta, gy*delta))
            xx, yy, xy, xt, yt = blur(terms.sum(1)*valid, 2*scale+2)
            ridge = .1*(xx+yy) + 1.e-5
            xx, yy = xx+ridge, yy+ridge
            det = xx*yy-xy*xy
            shift = xp.stack((yy*xt-xy*yt, xx*yt-xy*xt))/det
            flow += shift * xp.minimum(1., scale/xp.maximum(xp.hypot(*shift), 1.e-6))
    u, v = .5*flow
    old = _sample(a, x-u, y-v, xp)
    new = _sample(b, x+u, y+v, xp)
    cross, norm = blur(xp.stack(((2*old*new).sum(0), (old**2+new**2).sum(0))), 5.)
    return flow, cross/xp.maximum(norm, 1.e-8)


def reconstruct(a, b, x, y, flow, chi, confidence, divisions, xp, *, paths=None):
    """Share one trajectory and one set of weights across all moments."""
    h = 1./divisions
    # Each target has the same starting point and the motion estimate
    # is stationary within this pair. Reuse trajectory prefixes.
    if paths is None:
        paths = (trace(flow, x, y, -h, divisions-1, xp),
                 list(trace(flow, x, y, h, divisions-1, xp)))
    backward, forward = paths
    active = (chi if chi.ndim == 1 else _sample(chi, x, y, xp)) > 1
    reliable = _sample(confidence, x, y, xp) >= .15
    for k, (old, new) in enumerate(zip(backward, reversed(forward)), 1):
        t = k/divisions
        supported = old[2] & new[2] & reliable
        before = _sample(a, *old[:2], xp)
        after = _sample(b, *new[:2], xp)
        yield (1-t)*before + t*after, active, supported


@dataclass(frozen=True)
class Donor:
    coupled: object
    signal: object
    prior: object
    flux_weight: object


def _donor(frame, names, cfg, x, y, axis, sign, xp):
    from woof.core.moist import WRF_MOIST_ARRAY_SPECIES
    lookup = {n: key for key, n in oc._scheme_wrf_to_state(cfg.mp_physics).items()}
    if not set(names).issubset(lookup):
        raise oc.OfflineChildContractError(
            f"Parent inventory lacks direct transport fields {set(names)-set(lookup)}")
    with oc._ParentHistory(frame.path) as ds:
        def read(key):
            return xp.asarray(oc._read_record(ds, key))

        raw = {key: oc._read_record(ds, key) for key in ("ZNW", "ZNU", "P_TOP")}
        coeff, *_ = oc._vertical_coefficients(raw, ds)
        mu = read("MU") + read("MUB")
        mass = (xp.asarray(coeff["c1h"], dtype='f')[:, None, None]*mu
                + xp.asarray(coeff["c2h"], dtype='f')[:, None, None])
        q = xp.stack([read(lookup[n]) for n in names])
        xp.maximum(q, 0., out=q)
        u, v = read("U"), read("V")
        wind = .5*xp.stack((u[..., 1:]+u[..., :-1], v[:, 1:]+v[:, :-1]))
        scale = read("MAPFAC_M")
    water = q[[i for i, n in enumerate(names) if n in WRF_MOIST_ARRAY_SPECIES]]
    dz = xp.asarray(-np.diff(raw["ZNW"].ravel()))[:, None, None]
    weight = water.sum(0)*mass*dz
    prior = xp.concatenate(((wind*weight).sum(1)*scale, weight.sum(0)[None]))
    # Common signed normal velocity times layer and physical face length.
    # Gravity and constant grid length cancel in each side's ratio.
    uw, vw = _sample(wind, x, y, xp)
    normal = sign*xp.where(axis, vw, uw)
    flux_weight = normal*dz[:, 0]/_sample(scale, x, y, xp)
    return Donor(q*mass, water.max(1), prior, flux_weight)


def _motion(first, last, dt, spacing, xp):
    nd = _filters(xp)
    sigma = max(1., 10*dt/min(spacing))
    wx, wy, w = nd.gaussian_filter(first.prior+last.prior, (0., sigma, sigma))
    prior = xp.stack((wx*(dt/spacing[0]), wy*(dt/spacing[1])))/xp.maximum(w, 1.e-10)
    flow, confidence = track(first.signal, last.signal, prior, xp)
    chi = displacement_ratio(xp.concatenate((first.signal, last.signal)), flow, xp)
    return flow, chi, confidence


class Ring:
    """All ring columns in one gather, including both copies of a corner."""

    def __init__(self, p, width, xp):
        segments = []
        self.outer = []
        self.slices = {}
        start = 0
        for side in SIDES:
            horizontal = side in ("south", "north")
            shape = (width, p.child_nx) if horizontal else (p.child_ny, width)
            y, x = xp.indices(shape, dtype='f')
            if side == "east":
                x = p.child_nx-1-x
            if side == "north":
                y = p.child_ny-1-y
            direction = 1 if side in ("west", "south") else -1
            segments.append((x.ravel(), y.ravel(), xp.full(x.size, horizontal),
                             xp.full(x.size, direction, dtype='f')))
            self.slices[side] = slice(start, start+x.size)
            self.outer.append(slice(start, start+p.child_nx) if horizontal
                              else slice(start, start+x.size, width))
            start += x.size
        x, y, self.axis, self.sign = (xp.concatenate(a) for a in zip(*segments))
        self.x = p.i_parent_start - 1.5 + (x+.5)/p.parent_grid_ratio
        self.y = p.j_parent_start - 1.5 + (y+.5)/p.parent_grid_ratio
        self.width = width

    def pack(self, sides, names, xp):
        values = []
        for s in SIDES:
            slab = np.stack([sides[s][n] for n in names])
            values.append(slab.reshape(*slab.shape[:2], -1))
        return xp.asarray(np.concatenate(values, axis=-1), dtype='f')


def _anchor(snapshot, ring, names):
    sides = {}
    interior = {}
    for s in SIDES:
        sides[s] = oc.extract_lateral_side(snapshot.fields, s, ring.width)
        # One parent-derived row inside the relaxation zone, held constant
        # along the outward normal when the trajectory is unavailable.
        extra = oc.extract_lateral_side({n: snapshot.fields[n] for n in names},
                                        s, ring.width+1)
        interior[s] = {}
        for name, value in extra.items():
            row = value[..., -1:, :] if s in SIDES[2:] else value[..., -1:]
            interior[s][name] = np.broadcast_to(row, sides[s][name].shape)
    return sides, interior


def _fallback(a, b, inner0, inner1, t, chi, incoming, xp):
    # t*chi is elapsed time in units of the local crossing time tau.
    old = xp.maximum(0., 1.-(t*chi)**2)**2
    new = xp.maximum(0., 1.-((1.-t)*chi)**2)**2
    return xp.where(incoming, (1.-t)*old*a + t*new*b, (1.-t)*inner0 + t*inner1)


class Tables:
    """Stream FP32 intervals. Store each intermediate condensate row once.

    Original anchor sides stay resident. The anonymous file stores only
    transported fields. Read by offset so a checkpoint walk does not move
    another reader's cursor. The driver retains just one active interval.
    """
    validate = None
    _current = None

    def __init__(self, plan, names, ring):
        self.plan, self.names, self.ring = plan, names, ring
        self.anchors = []
        self.bounds = []
        self._rows = tempfile.TemporaryFile()
        self._lock = threading.Lock()
        self._locations = {}
        self._fingerprints = {}

    def append(self, row=None):
        i = len(self.bounds)
        self.bounds.append((float(i*self.plan.step), float((i+1)*self.plan.step)))
        if row is not None:
            data = np.ascontiguousarray(row, dtype='f')
            self._locations[i+1] = (self._rows.tell(), data.nbytes, data.shape)
            if self._rows.write(data) != data.nbytes:
                raise OSError("incomplete child transport table")

    def seal(self):
        for anchor in self.anchors:
            for side in anchor.values():
                for value in side.values():
                    value.flags.writeable = False
        self.anchors = tuple(self.anchors)
        self.bounds = tuple(self.bounds)

    def _offline_setup_cache(self):
        return self._fingerprints

    def __len__(self):
        return len(self.bounds)

    def _frame(self, k):
        index, sub = divmod(k, self.plan.divisions)
        a = self.anchors[index]
        if not sub:
            return a
        b = self.anchors[index+1]
        t = sub/self.plan.divisions
        sides = {}
        packed = None
        if k in self._locations:
            pos, size, shape = self._locations[k]
            with self._lock:
                self._rows.seek(pos)
                data = self._rows.read(size)
            packed = np.frombuffer(data, 'f').reshape(shape)
        for side in SIDES:
            sides[side] = {n: (1.-t)*v + t*b[side][n] for n, v in a[side].items()
                           if packed is None or n not in self.names}
            if packed is not None:
                for name, row in zip(self.names, packed[..., self.ring.slices[side]]):
                    sides[side][name] = row.reshape(a[side][name].shape)
        return sides

    def __getitem__(self, k):
        if isinstance(k, slice):
            return tuple(self[i] for i in range(*k.indices(len(self))))
        if k < 0:
            k += len(self)
        if not 0 <= k < len(self):
            raise IndexError(k)
        cached = self._current
        if cached is not None and cached[0] == k:
            return cached[1]
        a, b = self._frame(k), self._frame(k+1)
        start, end = self.bounds[k]

        def table(side, name):
            value = np.asarray(a[side][name], dtype='f')
            rate = ((np.asarray(b[side][name], dtype='d')-a[side][name])/(end-start)).astype('f')
            value.flags.writeable = rate.flags.writeable = False
            return oc.SideBoundary(value, rate)

        fields = {n: oc.FieldBoundary(**{s: table(s, n) for s in SIDES})
                  for n in sorted(a["west"])}
        iv = oc.BoundaryInterval(start, end, fields, ring_prepared=True)
        if self.validate:
            self.validate(iv)
        self._current = k, iv
        return iv


class Delivery:
    def __init__(self, ring, names, xp):
        self.ring, self.names, self.xp = ring, names, xp
        self.totals = xp.zeros((4, len(names), 4), dtype='d')
        self.coverage = xp.zeros((3, 4), dtype='d')
        self.maximum = 0.

    def count(self, active, valid):
        for j, s in enumerate(self.ring.outer):
            self.coverage[0, j] += active[s].size
            self.coverage[1, j] += active[s].sum()
            self.coverage[2, j] += (active[s] & valid[s]).sum()

    def integrate(self, original, served, wind, span):
        xp = self.xp
        # Trapezoids of outer-row delivery and inflow flux, against
        # unfiltered parent endpoints interpolated to the very same times.
        for j, s in enumerate(self.ring.outer):
            weight = xp.maximum(0., wind[..., s])
            for i, data in enumerate((original, served)):
                value = data[..., s]
                self.totals[i, :, j] += span*value.sum((1, 2), dtype='d')
                self.totals[i+2, :, j] += span*(value*weight).sum((1, 2), dtype='d')

    def update(self, report):
        def fraction(a, b):
            return float(a/b) if b > 0 else None

        def by_side(a, b):
            return {n: {s: fraction(v, w) for s, v, w in zip(SIDES, row, ref)}
                    for n, row, ref in zip(self.names, a, b)}

        total, active, valid = _host(self.coverage)
        original, served, inflow, delivered = _host(self.totals)
        flux = by_side(delivered, inflow)
        rows = by_side(served, original)
        lost = sorted({f"{n}/{s}" for values in (flux, rows) for n, row in values.items()
                       for s, v in row.items() if v is not None and v < .05})
        report.update(
            maximum_chi=self.maximum, near_zero=lost, served_fraction_of_source_by_side=rows,
            served_fraction_of_source={n: fraction(a.sum(), b.sum())
                                       for n, a, b in zip(self.names, served, original)},
            incoming_flux_ratio_by_side=flux,
            active_fraction_by_side={s: fraction(a, t) for s, a, t in zip(SIDES, active, total)},
            trajectory_coverage_by_side={s: fraction(v, a) for s, v, a in zip(SIDES, valid, active)})


def _host(array):
    return array if isinstance(array, np.ndarray) else array.get()


def _pair(first, last, inner0, inner1, cfg, spacing, tables, delivery, xp):
    ring, plan, names = tables.ring, tables.plan, tables.names
    n = plan.divisions
    dt = plan.seconds*n
    flow, chi, confidence = _motion(first, last, dt, spacing, xp)
    # A core may be absent at this location at BOTH archived times.
    # Associate its width with every edge point its trajectory can reach.
    paths = tuple(list(trace(flow, ring.x, ring.y, sign/n, n-1, xp)) for sign in (-1., 1.))
    ratio = _sample(chi, ring.x, ring.y, xp)
    for path in paths:
        for x, y, ok in path:
            ratio = xp.maximum(ratio, xp.where(ok, _sample(chi, x, y, xp), 0.))
    maximum = float(ratio.max())
    delivery.maximum = max(delivery.maximum, maximum)
    moving = reconstruct(first.coupled, last.coupled, ring.x, ring.y, flow,
                         ratio, confidence, n, xp, paths=paths)
    a, b = [ring.pack(side, names, xp) for side in tables.anchors[-2:]]
    inner0, inner1 = [ring.pack(side, names, xp) for side in (inner0, inner1)]
    previous, wind0 = a, first.flux_weight
    for k in range(1, n+1):
        t = k/n
        # A continuation may use the rest of the supplied archive. Keep
        # those rows intact, counting only the current run's delivery.
        start = tables.bounds[-1][1] if tables.bounds else 0.
        serving = start < cfg.run_seconds
        linear = (1-t)*a + t*b
        wind = (1-t)*first.flux_weight + t*last.flux_weight
        if k < n and maximum > 1.:
            moved, active, valid = next(moving)
            if serving:
                delivery.count(active, valid)
            fallback = _fallback(a, b, inner0, inner1, t, ratio, wind > 0, xp)
            value = xp.where(active, xp.where(valid, moved, fallback), linear)
            tables.append(_host(value))
        else:
            value = linear
            if k < n and serving:
                delivery.coverage[0] += xp.asarray([ratio[s].size for s in ring.outer])
            tables.append()
        if not serving:
            continue
        start, end = tables.bounds[-1]
        span = min(end, cfg.run_seconds)-start
        f = span/(end-start)
        alpha = (k-1)/n
        delivery.integrate((1-alpha)*a + alpha*b, previous, wind0, .5*span)
        if f < 1:
            t = alpha + f/n
            linear = (1-t)*a + t*b
            value = (1-f)*previous + f*value
            wind = (1-f)*wind0 + f*wind
        delivery.integrate(linear, value, wind, .5*span)
        previous, wind0 = value, wind


def prepare(contract, placement, cfg, plan, interpolate, backend, width, spec, relax):
    """Evaluate the full-field interpolant at ring coordinates for every seam."""
    started = time.perf_counter()
    xp = np if backend == "cpu" else __import__("cupy")
    ring = Ring(placement, width, xp)
    spacing = [d*placement.parent_grid_ratio for d in (cfg.dx, cfg.dy)]
    records = []
    previous = previous_inner = None
    for frame in contract.frames:
        snapshot = interpolate(frame)
        records.append(snapshot.receipt)
        if previous is None:
            names = oc.child_condensate(cfg, snapshot.fields)
            tables = Tables(plan, names, ring)
            delivery = Delivery(ring, names, xp)
        sides, inner = _anchor(snapshot, ring, names)
        tables.anchors.append(sides)
        donor = _donor(frame, names, cfg, ring.x, ring.y, ring.axis, ring.sign, xp)
        if previous is not None:
            _pair(previous, donor, previous_inner, inner, cfg, spacing, tables, delivery, xp)
        previous, previous_inner = donor, inner
    if delivery.maximum <= 1.:
        # No substeps are needed. Preserve original FP32 tables, timing,
        # and exact end-frame metadata, including in a partial final span.
        original = tuple(oc._single_precision_interval(oc.build_lateral_interval_from_sides(
            a, b, start_seconds=i*contract.interval_seconds,
            end_seconds=(i+1)*contract.interval_seconds))
            for i, (a, b) in enumerate(zip(tables.anchors, tables.anchors[1:])))
        report = oc.child_edge_plan(cfg, contract.interval_seconds, plan=plan)
        report.update(policy="linear", interval_seconds=contract.interval_seconds,
                      transport_table_bytes=0)
        delivery.update(report)
        return oc.OfflineBoundaryResult(oc.LateralBoundaries(original, width, spec, relax),
                                        tuple(records), time.perf_counter()-started, report)
    tables.seal()
    report = oc.child_edge_plan(cfg, contract.interval_seconds, plan=plan)
    delivery.update(report)
    report["transport_table_bytes"] = tables._rows.tell()
    return oc.OfflineBoundaryResult(oc.LateralBoundaries(tables, width, spec, relax),
                                    tuple(records), time.perf_counter()-started, report)

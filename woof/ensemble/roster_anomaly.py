"""A roster member's signed large-scale anomaly, added before native real initialization (EXPERIMENTAL).

A regional roster row whose perturbation is ``{kind: anomaly, at: [start,
boundaries]}`` prepares through the ordinary mapped chain with one extra
step: after each forcing time is mapped onto the model grid (the separate
initial analysis and every boundary knot alike), this module adds
``sign x scale x (donor member - donor mean)`` from a
``gpuwm.member-anomaly.v1`` declaration (:mod:`woof.ensemble.roster`), and
the ordinary real initializer then rebuilds mass, hydrostatics and the C-grid
state from the perturbed temperature, humidity, wind, height and surface
pressure.  Condensate, soil, skin and water temperature, snow, ice and the
land mask are not touched.

The increment is read on the donor's own regular grid, mapped bilinearly
onto the model's mass points, interpolated linearly in ln p onto each
column's own pressure (constant below the lowest donor level, tapered to
zero between 100 and 50 hPa), and linearly in time between donor knots.  It
is capped by the published recentring bounds (a cap is odd: the minus
member's capped increment is exactly the negative of the plus member's).  A
field capped at more than :data:`~woof.ensemble.roster.REFUSE_SHARE` of its
points at the start or :data:`~woof.ensemble.roster.BOUNDARY_REFUSE_SHARE`
at an edge time, or humidity clipped on more than
:data:`~woof.ensemble.roster.MOISTURE_REFUSE_SHARE` of the points of the
median level, refuses the member (a donor, unit or alignment fault, not a
perturbation).  A scale of 0 returns the mapped fields untouched.  Forcing
times may be built on several threads: each time judges its own levels, and
the shared receipt is written under a lock.

Humidity: with ``moisture_bound = "pair"`` (every declaration the roster door
writes) the specific-humidity increment is bounded at each point by the room
BOTH members of the +/- pair have, ``min(q, qsat(+) - q, qsat(-) - q)``, so
the plus and minus members stay within [0, saturation] and their mean is the
centre's start exactly where the bound acts.  Without it (an older
declaration) each member is clipped to its own [0, saturation] and the pair's
mean departs from the centre at clipped points.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading

import numpy as np

from woof.ensemble import roster as R

RECEIPT_SCHEMA = "gpuwm.member-anomaly-receipt.v1"
_TAPER_TOP_PA, _TAPER_BOTTOM_PA = 5000.0, 10000.0
#: Metgrid's surface level: a levels_hpa entry this large is the surface.
_SURFACE_LEVEL_HPA = 1100.0


def _module(array):
    try:
        import cupy
        return cupy.get_array_module(array)
    except ImportError:
        return np


def _isobaric(pressure):
    """Every level of ``pressure`` flat over the domain, by the initializer's own rule.

    The initializer reads a source's levels off ``PRES``
    (:func:`woof.ingest.real.source_column_assembly`); once the anomaly has
    scaled an isobaric ``PRES`` with its surface the field no longer says, so
    this reads it first.
    """
    from woof.ingest.real import COLUMN_ASSEMBLY_ISOBARIC_TOLERANCE_PA
    return all(float(plane.max()) - float(plane.min()) <= COLUMN_ASSEMBLY_ISOBARIC_TOLERANCE_PA
               for plane in pressure)


def _utc(value):
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class MemberAnomaly:
    """One declaration, opened and checked once per preparation."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.document = json.loads(self.path.read_text(encoding="utf-8"))
        if self.document.get("schema") != R.ANOMALY_SCHEMA:
            raise ValueError(f"{self.path} is not a {R.ANOMALY_SCHEMA} declaration")
        donor = self.document["donor"]
        self.store = R.DonorStore((self.path.parent / donor["store"]).resolve())
        if self.store.sha256 != donor["store_sha256"]:
            raise ValueError("the member anomaly's donor store differs from the one it declared")
        self.member, self.mean = donor["member"], donor.get("mean", "mean")
        self.sign, self.scale = int(self.document["sign"]), float(self.document["scale"])
        self.at = tuple(self.document["at"])
        self.caps = {key: float(value) for key, value in self.document.get("caps", R.ANOMALY_CAPS).items()}
        self.refuse_share = float(self.document.get("refuse_share", R.REFUSE_SHARE))
        self.moisture_refuse_share = float(self.document.get("moisture_refuse_share", R.MOISTURE_REFUSE_SHARE))
        self.boundary_refuse_share = float(self.document.get("boundary_refuse_share", R.BOUNDARY_REFUSE_SHARE))
        self.moisture_bound = str(self.document.get("moisture_bound", "clip"))
        if self.moisture_bound not in ("clip", "pair"):
            raise ValueError(f"{self.path}: moisture_bound is clip or pair, not {self.moisture_bound!r}")
        self.identity = R.anomaly_identity(self.path)
        self.times = tuple(_utc(self.store.cycle).replace(tzinfo=timezone.utc) + _hours(lead)
                           for lead in self.store.leads)
        self.receipt = {"schema": RECEIPT_SCHEMA, "declaration": str(self.path),
                        "identity": self.identity, "times": []}
        self._weights = None
        # Forcing times are built on several threads (woof.mapped_direct, forcing_time_workers): the receipt is
        # shared, so it is appended and written under one lock.  THE BREAKAGE THIS PREVENTS: the per-time moisture
        # detail lived on the instance, so a time judged its moisture refusal on another time's levels (a card run
        # of 2026-12-10 with 3 workers: one receipt time held 3 details, the next 1).
        self._lock = threading.Lock()

    def _record(self, row, *, write=False):
        with self._lock:
            self.receipt["times"].append(row)
            if write:
                self._write_locked()

    # -- the increment on the donor grid ------------------------------------
    def donor_increment(self, valid_time):
        """``sign x scale x (member - mean)`` on the donor grid at ``valid_time`` (float64 planes)."""
        valid_time = _utc(valid_time)
        position = bisect_left(self.times, valid_time)
        if position < len(self.times) and self.times[position] == valid_time:
            pairs = ((position, 1.0),)
        elif position == 0 or position == len(self.times):
            raise ValueError(f"the member anomaly's donor knots {self.times[0]:%Y-%m-%dT%H}Z.."
                             f"{self.times[-1]:%Y-%m-%dT%H}Z do not hold {valid_time:%Y-%m-%dT%H:%M}Z")
        else:
            left, right = self.times[position - 1], self.times[position]
            weight = (valid_time - left).total_seconds() / (right - left).total_seconds()
            pairs = ((position - 1, 1.0 - weight), (position, weight))
        total = None
        for index, weight in pairs:
            lead = self.store.leads[index]
            member = np.asarray(self.store.array(self.member, lead), dtype=np.float64)
            mean = np.asarray(self.store.array(self.mean, lead), dtype=np.float64)
            part = weight * (member - mean)
            total = part if total is None else total + part
        return float(self.sign) * self.scale * total

    def applies(self, valid_time, start_time):
        valid_time, start_time = _utc(valid_time), _utc(start_time)
        if valid_time == start_time:
            return "start" in self.at
        return "boundaries" in self.at

    # -- mapping onto the model grid ----------------------------------------
    def _bilinear(self, latitude, longitude):
        key = (latitude.shape, float(latitude.flat[0]), float(longitude.flat[0]),
               float(latitude.flat[-1]), float(longitude.flat[-1]))
        if self._weights is not None and self._weights[0] == key:
            return self._weights[1]
        lat_axis, lon_axis = self.store.latitude, self.store.longitude
        dlat, dlon = lat_axis[1] - lat_axis[0], lon_axis[1] - lon_axis[0]
        lon = np.where(longitude > 180.0, longitude - 360.0, longitude)
        fy = (np.asarray(latitude, dtype=np.float64) - lat_axis[0]) / dlat
        fx = (np.asarray(lon, dtype=np.float64) - lon_axis[0]) / dlon
        if (fy.min() < 0 or fx.min() < 0 or fy.max() > lat_axis.size - 1 or fx.max() > lon_axis.size - 1):
            raise ValueError("the model grid reaches outside the member anomaly's donor box; "
                             "prepare the donor for this domain")
        i0 = np.minimum(np.floor(fy).astype(np.int64), lat_axis.size - 2)
        j0 = np.minimum(np.floor(fx).astype(np.int64), lon_axis.size - 2)
        wy, wx = fy - i0, fx - j0
        weights = (i0, j0, wy, wx)
        self._weights = (key, weights)
        return weights

    def on_grid(self, planes, latitude, longitude):
        i0, j0, wy, wx = self._bilinear(latitude, longitude)
        return (planes[:, i0, j0] * (1 - wy) * (1 - wx) + planes[:, i0 + 1, j0] * wy * (1 - wx)
                + planes[:, i0, j0 + 1] * (1 - wy) * wx + planes[:, i0 + 1, j0 + 1] * wy * wx)

    # -- application ---------------------------------------------------------
    def apply(self, met, latitude, longitude, *, start_time, rotation=None):
        """``met`` with the increment added (or ``met`` itself when this time takes none).

        ``rotation`` is the grid's ``(SINALPHA, COSALPHA)`` at mass points: the donor's winds are eastward and
        northward and ``met``'s are along the grid.  None is a grid whose rows run east.
        """
        valid_time = _utc(met.valid_time)
        row = {"valid_time": valid_time.isoformat(), "applied": False}
        if not self.applies(valid_time, start_time) or self.scale == 0.0:
            self._record(row)
            return met
        fields = dict(met.fields)
        reference = fields["TT"]
        xp = _module(reference)
        increment = self.on_grid(self.donor_increment(valid_time), latitude, longitude)
        planes = {key: increment[value] for key, value in self.store.planes.items()}
        if rotation is not None:
            # THE BREAKAGE THIS PREVENTS (21 Dec 2026): the increment's winds were added unturned, so away from the
            # grid's central meridian a member's wind pattern pointed off by the turning of the grid there: 6 degrees
            # at the corners of a 1500 km domain (0.95 m/s at worst at 850 hPa on a case), 23 degrees over the lower 48.
            sina, cosa = (xp.asarray(value, dtype=xp.float64) for value in rotation)
            for east, north in (("UU", "VV"), ("U10", "V10")):
                # The donor's planes lie in host memory, the grid's turning where the start is made: on the card every
                # pattern member of a turned grid stopped here with a TypeError (25 Dec 2026).
                u, v = (xp.asarray(planes[key], dtype=xp.float64) for key in (east, north))
                planes[east], planes[north] = u * cosa + v * sina, v * cosa - u * sina
        levels_pa = self.store.levels_pa
        psfc = xp.asarray(fields["PSFC"], dtype=xp.float64)
        source_levels = getattr(met, "source_levels", None)
        if "PRES" in fields:
            pressure = xp.asarray(fields["PRES"], dtype=xp.float64)
            if source_levels is None and _isobaric(pressure):
                # A pressure-level source (RRFS, HRRR pressure levels): its
                # PRES is scaled with the surface below like every other, and
                # the snapshot keeps saying it is isobaric, so the initializer
                # still assembles its columns as real.exe does
                # (woof.ingest.real.source_column_assembly).
                source_levels = "isobaric"
        else:
            levels = np.asarray(met.levels_hpa, dtype=np.float64)
            pressure = xp.asarray(levels[:, None, None] * 100.0, dtype=xp.float64) * xp.ones_like(psfc)[None]
            surface = levels > _SURFACE_LEVEL_HPA
            if surface.any():
                pressure[xp.asarray(np.flatnonzero(surface))] = psfc[None]
        vertical = _VerticalPlan(xp, levels_pa, pressure)
        stats = {}
        detail = []
        limit = self.refuse_share if valid_time == _utc(start_time) else self.boundary_refuse_share

        def capped(name, values):
            cap = self.caps[name]
            raw = values
            over = int(xp.count_nonzero(xp.abs(raw) > cap))
            share = over / max(1, int(raw.size))
            stats[name] = {"capped_points": over, "capped_share": round(share, 8),
                           "increment_sum": float(xp.sum(raw)), "increment_l1": float(xp.sum(xp.abs(raw))),
                           "increment_max_abs": float(xp.max(xp.abs(raw))) if raw.size else 0.0}
            if share > limit:
                self._record(dict(row, refused=True, fields=dict(stats)), write=True)
                raise ValueError(f"member anomaly refused: {name} is capped at {share:.2%} of its points "
                                 f"at {valid_time:%Y-%m-%dT%H}Z (above {limit:.1%}): a donor or "
                                 "alignment fault, not a perturbation")
            return xp.clip(raw, -cap, cap)

        def mass(name):
            return xp.asarray(planes[name], dtype=xp.float64)

        old_t = xp.asarray(fields["TT"], dtype=xp.float64)
        new_t = old_t + capped("TT", vertical.apply(mass("TT")))
        fields["TT"] = new_t.astype(xp.float32)
        for key in ("UU", "VV"):
            inc = vertical.apply(mass(key))
            inc = _stagger(xp, inc, key)
            fields[key] = (xp.asarray(fields[key], dtype=xp.float64) + capped(key, inc)).astype(xp.float32)
        if "GHT" in fields:
            fields["GHT"] = (xp.asarray(fields["GHT"], dtype=xp.float64)
                             + capped("GHT", vertical.apply(mass("GHT")))).astype(xp.float32)
        d_psfc = capped("PSFC", xp.asarray(planes["PSFC"][0], dtype=xp.float64))
        new_psfc = psfc + d_psfc
        # The mirror member's start (the other sign): caps are odd, so its increments are these negated.
        mirror_t, mirror_psfc = 2.0 * old_t - new_t, psfc - d_psfc
        fields["PSFC"] = new_psfc.astype(xp.float32)
        if "PRES" in fields:
            # A terrain-following column follows its surface: sigma-like scaling,
            # under 2 % at the 2,000 Pa cap.
            fields["PRES"] = (pressure * (new_psfc / psfc)[None]).astype(xp.float32)
            new_pressure = pressure * (new_psfc / psfc)[None]
            mirror_pressure = pressure * (mirror_psfc / psfc)[None]
        else:
            new_pressure = mirror_pressure = pressure
        dq = capped("SPFH", vertical.apply(mass("SPFH")))
        clipped = self._humidity(xp, fields, "SPFH", "RH", old_t, new_t, pressure, new_pressure, dq,
                                 detail=detail, mirror=(mirror_t, mirror_pressure))
        old_t2 = xp.asarray(fields["T2"], dtype=xp.float64) if "T2" in fields else None
        if old_t2 is not None:
            new_t2 = old_t2 + capped("T2", xp.asarray(planes["T2"][0], dtype=xp.float64))
            fields["T2"] = new_t2.astype(xp.float32)
            dq2 = capped("Q2", xp.asarray(planes["Q2"][0], dtype=xp.float64))
            clipped2 = self._humidity(xp, fields, "Q2", "RH2", old_t2[None], new_t2[None], psfc[None],
                                      new_psfc[None], dq2[None], surface=True, detail=detail,
                                      mirror=((2.0 * old_t2 - new_t2)[None], mirror_psfc[None]))
        else:
            clipped2 = []
        for key in ("U10", "V10"):
            if key in fields:
                inc = _stagger(xp, xp.asarray(planes[key], dtype=xp.float64), key)
                fields[key] = (xp.asarray(fields[key], dtype=xp.float64) + capped(key, inc[0])).astype(xp.float32)
        # Levels below 100 hPa only: above it the increment tapers to nothing.
        judged = [level["clipped_at_zero"] + level["clipped_at_saturation"] for row_detail in detail
                  for level in row_detail["levels"] if level["pressure_hpa_median"] >= 100.0]
        worst = max(judged + [0.0])
        typical = float(np.median(judged)) if judged else 0.0
        row.update(applied=True, fields=stats, moisture_clipped_share_max_level=round(worst, 8),
                   moisture_clipped_share_by_level=[round(v, 8) for v in clipped + clipped2],
                   moisture_clipped_share_median_level=round(typical, 8),
                   moisture_detail=detail, moisture_refuse_share=self.moisture_refuse_share,
                   moisture_bound=self.moisture_bound,
                   moisture_rule=("pair: the increment is bounded by the room both members have, so the +/- "
                                  "pair's specific humidity averages to the centre's at every point except where a "
                                  "member's own cooling leaves the centre's humidity above its saturation; there it "
                                  "is held at saturation and the pair's mean is off the centre by at most "
                                  "pair_mean_residual_max_kg_kg (held_at_own_saturation: the share of the level)"
                                  if self.moisture_bound == "pair" else
                                  "clip: each member is clipped to its own [0, saturation]; at clipped points the "
                                  "pair's mean departs from the centre (the clipped shares above)"))
        if typical > self.moisture_refuse_share:
            self._record(dict(row, refused=True), write=True)
            raise ValueError(f"member anomaly refused: humidity clipped at {typical:.2%} of the points of the "
                             f"median level at {valid_time:%Y-%m-%dT%H}Z (above {self.moisture_refuse_share:.0%}; "
                             f"the worst level {worst:.2%}): a unit or donor fault, not a perturbation")
        self._record(row)
        if source_levels != getattr(met, "source_levels", None):
            return replace(met, fields=fields, source_levels=source_levels)
        return replace(met, fields=fields)

    def _humidity(self, xp, fields, specific, relative, old_t, new_t, old_p, new_p, dq, *, detail, surface=False,
                  mirror=None):
        """Add the specific-humidity increment, kept within [0, saturation]; returns clipped shares per level.

        ``mirror`` is the other sign's ``(temperature, pressure)``: with ``moisture_bound = "pair"`` the
        increment is bounded by the room both members have, so the pair's mean is the centre's.
        Each level's clipped shares are appended to ``detail``, the calling time's own list.
        """
        if specific in fields:
            base = xp.asarray(fields[specific], dtype=xp.float64)
            if surface:
                base = base[None]
            q_old = base
        elif relative in fields:
            rh = xp.asarray(fields[relative], dtype=xp.float64)
            if surface:
                rh = rh[None]
            q_old = R.specific_humidity(rh, old_t, old_p, xp=xp)
        else:
            raise ValueError(f"the mapped fields carry neither {specific} nor {relative}")
        q_sat_old = R.saturation_q(old_t, old_p, xp=xp)
        q_sat = R.saturation_q(new_t, new_p, xp=xp)
        raw = q_old + dq
        # A base value already outside [0, saturation] belongs to the source; it is kept, never made worse.
        outside = (q_old < 0.0) | (q_old > q_sat_old * (1.0 + 1e-6))
        if self.moisture_bound == "pair" and mirror is not None:
            q_sat_mirror = R.saturation_q(mirror[0], mirror[1], xp=xp)
            room = xp.maximum(xp.minimum(xp.minimum(q_old, q_sat - q_old), q_sat_mirror - q_old), 0.0)
            paired = q_old + xp.clip(dq, -room, room)
            # Where this member's own cooling (or lower pressure) leaves even the centre's humidity above its
            # saturation, it is held at saturation: the one place the pair's mean departs from the centre, by
            # half of what is removed here (reported per level).
            q_new = xp.minimum(paired, q_sat)
            held = (q_new < paired) & ~outside
        else:
            q_new = xp.clip(raw, 0.0, q_sat)
            held = None
        changed = (q_new != raw) & ~outside
        shares = [float(xp.count_nonzero(changed[k])) / max(1, int(changed[k].size)) for k in range(changed.shape[0])]
        size = max(1, int(changed[0].size))
        detail.append({"field": specific if specific in fields else relative, "levels": [
            {"level": k, "pressure_hpa_median": round(float(xp.median(new_p[k])) / 100.0, 1),
             "clipped_at_zero": round(float(xp.count_nonzero((raw[k] < 0.0) & ~outside[k])) / size, 6),
             "clipped_at_saturation": round(float(xp.count_nonzero((raw[k] > q_sat[k]) & ~outside[k])) / size, 6),
             "bounded": round(float(xp.count_nonzero(changed[k])) / size, 6),
             **({} if held is None else {
                 "held_at_own_saturation": round(float(xp.count_nonzero(held[k])) / size, 6),
                 "pair_mean_residual_max_kg_kg": float(0.5 * xp.max(xp.where(held[k], paired[k] - q_new[k], 0.0)))}),
             "base_outside": round(float(xp.count_nonzero(outside[k])) / size, 6)}
            for k in range(changed.shape[0])]})
        if specific in fields:
            out = xp.where(outside, q_old, q_new)
            fields[specific] = (out[0] if surface else out).astype(xp.float32)
        else:
            out = xp.clip(R.relative_humidity(q_new, new_t, new_p, xp=xp), 0.0, 100.0)
            out = xp.where(outside, rh, out)
            fields[relative] = (out[0] if surface else out).astype(xp.float32)
        return shares

    def receipt_path(self):
        return self.path.with_name(self.path.stem + "-receipt.json")

    def write_receipt(self, path=None):
        with self._lock:
            return self._write_locked(path)

    def _write_locked(self, path=None):
        path = Path(path or self.receipt_path())
        path.parent.mkdir(parents=True, exist_ok=True)
        # Times in time order, whichever thread built each first.
        document = dict(self.receipt, times=sorted(self.receipt["times"], key=lambda row: row["valid_time"]))
        staging = path.with_name(path.name + ".tmp")
        staging.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        staging.replace(path)
        return path


def _hours(lead):
    from datetime import timedelta
    return timedelta(hours=int(lead))


def _stagger(xp, inc, key):
    """A mass-point increment on the U (x) or V (y) face points by the mean of its neighbours."""
    if key.startswith("U"):
        inner = 0.5 * (inc[..., :-1] + inc[..., 1:])
        return xp.concatenate((inc[..., :1], inner, inc[..., -1:]), axis=-1)
    inner = 0.5 * (inc[..., :-1, :] + inc[..., 1:, :])
    return xp.concatenate((inc[..., :1, :], inner, inc[..., -1:, :]), axis=-2)


class _VerticalPlan:
    """Linear-in-ln-p weights from the donor's isobaric levels to every target point's pressure."""

    def __init__(self, xp, levels_pa, pressure):
        order = np.argsort(levels_pa)                       # ascending pressure
        self.order = order
        source = np.log(np.asarray(levels_pa, dtype=np.float64)[order])
        target = xp.log(xp.maximum(pressure, 1.0))
        source_x = xp.asarray(source)
        index = xp.searchsorted(source_x, target.ravel()).reshape(target.shape)
        index = xp.clip(index, 1, source.size - 1)
        left = source_x[index - 1]
        right = source_x[index]
        weight = xp.clip((target - left) / (right - left), 0.0, 1.0)
        taper = xp.clip((target - math.log(_TAPER_TOP_PA)) / (math.log(_TAPER_BOTTOM_PA) - math.log(_TAPER_TOP_PA)),
                        0.0, 1.0)
        self.xp, self.index, self.weight, self.taper = xp, index, weight, taper

    def apply(self, planes):
        xp = self.xp
        planes = planes[xp.asarray(self.order)]
        low = xp.take_along_axis(planes, self.index - 1, axis=0) if planes.shape[1:] == self.index.shape[1:] else None
        if low is None:
            raise ValueError("the anomaly and the mapped pressure disagree in shape")
        high = xp.take_along_axis(planes, self.index, axis=0)
        return (low * (1.0 - self.weight) + high * self.weight) * self.taper


def open_member_anomaly(path):
    """The declaration a [fetch] ``anomaly`` key names, opened; None for None."""
    return None if path is None else MemberAnomaly(path)

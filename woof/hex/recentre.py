"""Recentre an ensemble on a supplied analysis, on the GPU, on any hex mesh (experimental, opt-in).

    woof hex recentre --analysis A.nc --ensemble RUN [--recenter-humidity relative|specific]
    woof hex regional ... --members SPEC --recenter-on A.nc          (a stage of the region ensemble)
    woof hex ensemble --manifest M --analysis A.nc ...               (the hourly global ensemble)

Each member's start becomes ``a + (x_i - mean)``: the centre is the supplied analysis ``a``, the spread is the
members' own.  Every field in :data:`FIELD_KINDS` that the analysis and the members carry moves; every other field
is the analysis's (the output starts as a copy of it).  A field the members carry and the analysis does not is the
member's own.

Water and number concentrations.  Under ``relative`` humidity (the default here) vapour, condensate and snow on the
ground move as a ratio, so they are never negative and the members' mean ratio is one: vapour (and the aerosol
numbers) as ``a * x_i / mean``, cloud, rain, ice and snow as ``a * (x_i + a) / (mean + a)`` (:data:`PLAIN_RATIO`), ``a``
where every member has none.  A negative value in a start reads as zero.  Under ``specific`` they move additively and a
member that would go below zero is refused by name (no clipping: a clip moves the centre and the covariance).  THE
BREAKAGE ``relative`` PREVENTS (30 Nov 2026, 27 Nov 06Z, 24/3 km globe): an RRFS-GFS analysis plus GEFS
member-minus-mean perturbations made vapour negative in 270,283 to 354,830 of 95,479,582 cell-levels per member, so the
additive recentre refused every member.  Number concentrations move as a ratio under either setting: an additive
count has no meaning.  THE BREAKAGE THE SECOND FORM PREVENTS (Florida, 20 Aug 2026 17:15 UTC, five members): with
``a * x_i / mean`` for rain too, the one member of n that had rain at a point got n times the analysis's and the others
none, a trace of 1e-12 kg/kg included, and a column of 34 kg/m2 of rain and hail became 157.  A member that starts dry (a REFS member, init cloud all zero) takes the analysis's cloud and
precipitation: the members' mean is zero there, so the ratio is one.

The updraft.  ``w`` moves additively like the other winds, but where the analysis and a member hold the same storm the
sum of both is no storm either of them has: 25 and 30 m/s became 48.  Where a result would pass the strongest up- or
downdraft that the analysis and the members have at that point by more than :data:`W_MARGIN`, the members' departures
are made smaller there, all by one factor, so their mean stays the analysis (:func:`_updraft_share`).

The rim (limited-area meshes).  A regional member's lateral boundaries are its own forecast, so the increment
``recentred - member`` is tapered to zero over the boundary zone: weight 1 inside (``bdyMaskCell == 0``), a linear ramp
over the relaxation rows (``1 <= bdyMaskCell <= nRelaxZone``, MPAS numbers them 1 innermost to 5 outermost:
weights 5/6 .. 1/6) and 0 on the specified rows (``bdyMaskCell > nRelaxZone``); ``bdyMaskEdge`` for winds.  The
member's boundary frame at the start time gets the same increment, so the start and its first boundary frame agree on
every cell the boundary relaxation reads.  THE BREAKAGE THE TAPER PREVENTS: an untapered recentre puts the analysis
in the specified rows while the boundary frame there is the member's, so the first step's relaxation pulls a seam
along the rim.  A global mesh has no boundary zone and every cell has weight 1.

The arithmetic runs on the GPU in float64, block by block along the mesh's cells or edges, so any mesh fits a card;
the files are read and written through netCDF.  No card, no recentre: the stage stops with one line (no CPU path).
A regional member is recentred in place: its own start and first boundary frame are kept as hard links in
``<member work dir>/recentre/before/`` (a second recentre starts from those) and a receipt per member is written
beside them (``recentre-receipt.json``) with the spread before and after.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Mapping, Sequence

from .ensemble import EnsembleRefusal

SCHEMA = "gpuwm-hex.recentre/v1"
ENSEMBLE_SCHEMAS = ("gpuwm-hex.regional-ensemble/v1", "gpuwm-hex.global-ensemble/v1")
HUMIDITY = ("relative", "specific")

#: How each prognostic field moves.  A field is a row: a new one is a line here, not a code path.
#:   additive  a + (x - mean)
#:   positive  additive; refused where it reaches zero or below
#:   fraction  additive; refused outside [0, 1]
#:   water     relative humidity: a * x / mean (a where every member has none); specific: additive, refused below 0
#:   count     a number concentration: a * x / mean under either humidity
FIELD_KINDS: dict[str, str] = {
    "theta": "positive", "rho": "positive", "u": "additive", "w": "additive", "surface_pressure": "positive",
    "qv": "water", "qc": "water", "qr": "water", "qi": "water", "qs": "water", "qg": "water", "qh": "water",
    "nc": "count", "ni": "count", "nr": "count", "ns": "count", "ng": "count", "nh": "count",
    "nifa": "count", "nwfa": "count", "volg": "count", "volh": "count", "tke": "count",
    # P3's rime mass and volume scale with the ice they are part of, so the rime density is kept.
    "qir": "count", "qib": "count",
    "skintemp": "positive", "tslb": "positive", "smois": "fraction", "sh2o": "fraction",
    "snow": "water", "snowh": "water",
    # Diagnostics a cold start recomputes, moved too so the start file (and its first maps) is the recentred state:
    # the reconstructed winds are linear in u, so additive keeps them exact inside the rim.
    "uReconstructZonal": "additive", "uReconstructMeridional": "additive", "pressure": "positive",
    "pressure_p": "additive", "t2m": "positive", "q2": "water", "u10": "additive", "v10": "additive",
}
#: A start without these is not a hex init.
REQUIRED = ("theta", "rho", "qv", "u", "w")
#: Fields every member and the analysis must share bit for bit: the same mesh, order, vertical grid and clock.
IDENTITY = ("indexToCellID", "indexToEdgeID", "zgrid", "rho_base", "theta_base", "xtime")
WATER_KINDS = ("water", "count")
#: Never near zero in air, so the plain ratio ``a * x / mean`` is right for them and keeps the members' whole spread.
#: Every other water or count field is absent from most of the air and takes ``a * (x + a) / (mean + a)``.
PLAIN_RATIO = ("qv", "q2", "nifa", "nwfa")
#: How far past the strongest vertical wind of the analysis and the members at a point a result may go, m/s.  Waves and
#: slope winds in quiet air stay under it and are not touched; two storms added are far over it.
W_MARGIN = 1.0


class RecentreRefusal(EnsembleRefusal):
    """A recentre that would mix meshes, clocks or members, or write a nonphysical start."""


# ---------------------------------------------------------------------------------------------------------------------
# the device
# ---------------------------------------------------------------------------------------------------------------------
def require_gpu():
    """CuPy with a visible card, or one line saying why not (no CPU fallback)."""
    banned = [name for name in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU")
              if os.environ.get(name, "") not in ("", "0")]
    if banned:
        raise RecentreRefusal(f"recentre runs on the GPU and this process is told to use none ({banned[0]}); "
                              "run it where a card is granted (the card queue)")
    try:
        import cupy as cp
        count = cp.cuda.runtime.getDeviceCount()
    except Exception as error:      # ImportError, CUDARuntimeError: both mean no card here
        raise RecentreRefusal(f"recentre runs on the GPU and this process sees no CUDA device "
                              f"({type(error).__name__}: {error}); run it through the card queue") from None
    if count < 1:
        raise RecentreRefusal("recentre runs on the GPU and this process sees no CUDA device; "
                              "run it through the card queue")
    return cp


def rim_weights(mask, n_relax: int | None = None):
    """The increment's weight per cell (or edge) from MPAS's boundary mask (numpy, float64).

    0 interior -> 1; relaxation rows 1..n_relax (1 innermost) -> (n_relax + 1 - m) / (n_relax + 1);
    specified rows (m > n_relax) -> 0."""
    import numpy as np
    if n_relax is None:
        from .regional_v841 import N_RELAX_ZONE
        n_relax = N_RELAX_ZONE
    m = np.asarray(mask, dtype=np.int64)
    ramp = (n_relax + 1 - m) / float(n_relax + 1)
    return np.where(m <= 0, 1.0, np.where(m > n_relax, 0.0, ramp)).astype(np.float64)


# ---------------------------------------------------------------------------------------------------------------------
# the files
# ---------------------------------------------------------------------------------------------------------------------
def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _clock(dataset) -> str:
    import numpy as np
    raw = dataset["xtime"][0]
    if isinstance(raw, (str, bytes)):
        return (raw.decode() if isinstance(raw, bytes) else raw).strip()
    raw = np.asarray(raw)
    if raw.dtype.kind == "U":
        return "".join(raw.reshape(-1).tolist()).strip()
    return b"".join(raw.reshape(-1).tolist()).decode().strip()


def _same(a, b) -> bool:
    import numpy as np
    x, y = np.asarray(a[...]), np.asarray(b[...])
    return x.shape == y.shape and np.array_equal(x, y)


def _spatial_axis(dimensions: Sequence[str]) -> int:
    for axis, name in enumerate(dimensions):
        if name in ("nCells", "nEdges"):
            return axis
    raise RecentreRefusal(f"a field with dimensions {tuple(dimensions)} lies on neither cells nor edges")


def _fill(variable):
    for key in ("_FillValue", "missing_value"):
        if key in variable.ncattrs():
            return float(variable.getncattr(key))
    return None


class _Field:
    """One field's reads, block by block along its cells or edges, onto the card as float64."""

    def __init__(self, cp, name: str, variables: Sequence[Any], what: Sequence[str]):
        self.cp, self.name, self.variables, self.what = cp, name, variables, what
        first = variables[0]
        self.dimensions = first.dimensions
        self.shape = first.shape
        for variable, label in zip(variables, what):
            if variable.dimensions != self.dimensions or variable.shape != self.shape:
                raise RecentreRefusal(f"{label} {name} has dimensions {variable.dimensions} {variable.shape}; "
                                      f"the analysis has {self.dimensions} {self.shape}")
        self.axis = _spatial_axis(self.dimensions)
        self.rows = int(self.shape[self.axis])
        self.row_values = 1
        for axis, size in enumerate(self.shape):
            if axis != self.axis:
                self.row_values *= int(size)

    def index(self, start: int, stop: int) -> tuple:
        key = [slice(None)] * len(self.shape)
        key[self.axis] = slice(start, stop)
        return tuple(key)

    def read(self, which: int, start: int, stop: int):
        import numpy as np
        cp = self.cp
        variable = self.variables[which]
        host = np.ascontiguousarray(np.asarray(variable[self.index(start, stop)]))
        value = cp.asarray(host).astype(cp.float64)
        fill = _fill(variable)
        bad = int((~cp.isfinite(value)).sum())
        if fill is not None:
            bad += int((value == fill).sum())
        if bad:
            raise RecentreRefusal(f"{self.what[which]} {self.name} holds {bad} missing or nonfinite values; "
                                  "a recentre would spread them into every member")
        return value


def _weights_for(cp, field: _Field, cells, edges, start: int, stop: int):
    """The rim weights broadcast onto a block, or None on a mesh with no boundary zone."""
    source = edges if "nEdges" in field.dimensions else cells
    if source is None:
        return None
    block = cp.asarray(source[start:stop])
    shape = [1] * len(field.shape)
    shape[field.axis] = stop - start
    return block.reshape(shape)


def recentre_files(members: Sequence[str | Path], analysis: str | Path, outputs: Sequence[str | Path], *,
                   humidity: str = "relative", taper: bool = True,
                   lbc_frames: Sequence[tuple[str | Path, str | Path] | None] | None = None,
                   labels: Sequence[str] | None = None, block_bytes: int | None = None,
                   attributes: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Write ``outputs[i]`` = analysis + (members[i] - mean), tapered over a boundary zone, on the GPU.

    ``lbc_frames[i]`` = (member's boundary frame at the start time, where its recentred copy goes) or None.
    Returns the facts the receipts carry: fields and kinds, spread before and after, increments, rim and frame facts.
    """
    import numpy as np
    from netCDF4 import Dataset

    if humidity not in HUMIDITY:
        raise RecentreRefusal(f"recentre humidity must be one of {', '.join(HUMIDITY)}, not {humidity!r}")
    members = [Path(p) for p in members]
    outputs = [Path(p) for p in outputs]
    labels = list(labels) if labels is not None else [f"member {i + 1}" for i in range(len(members))]
    lbc_frames = list(lbc_frames) if lbc_frames is not None else [None] * len(members)
    if len(members) < 2:
        raise RecentreRefusal(f"recentre needs at least two members to take a spread from; {len(members)} given")
    if not (len(outputs) == len(labels) == len(lbc_frames) == len(members)):
        raise RecentreRefusal("recentre needs one output, label and boundary-frame entry per member")
    if len({p.resolve() for p in members}) != len(members):
        raise RecentreRefusal("two members name the same start; a copied file adds no spread and would be "
                              "counted twice in the mean")
    cp = require_gpu()
    started = time.monotonic()
    analysis = Path(analysis)
    with Dataset(analysis) as base:
        missing = [name for name in REQUIRED + IDENTITY if name not in base.variables]
        if missing:
            raise RecentreRefusal(f"{analysis} is not a hex init: it lacks {', '.join(missing)}")
        start_time = _clock(base)
        for path, label in zip(members, labels):
            with Dataset(path) as ds:
                for name in IDENTITY + ("bdyMaskCell", "bdyMaskEdge"):
                    if (name in base.variables) != (name in ds.variables):
                        raise RecentreRefusal(f"{label} and the analysis disagree on {name}: one carries it; "
                                              "they are not on one mesh")
                    if name in base.variables and not _same(ds[name], base[name]):
                        raise RecentreRefusal(f"recenter {name} differs between {label} ({path}) and the analysis "
                                              f"({analysis}); build the analysis on the members' mesh and clock")
        with Dataset(members[0]) as first:
            fields = [name for name in FIELD_KINDS if name in base.variables and name in first.variables]
            inherited = [name for name in FIELD_KINDS if name in first.variables and name not in base.variables]
        for path, label in zip(members[1:], labels[1:]):
            with Dataset(path) as ds:
                lacking = [name for name in fields + inherited if name not in ds.variables]
                if lacking:
                    raise RecentreRefusal(f"{label} lacks {', '.join(lacking)}, which the first member carries; "
                                          "the members were not built alike")
        cells = edges = None
        rim: dict[str, Any] = {"tapered": False}
        if taper and "bdyMaskCell" in base.variables:
            mask_cell = np.asarray(base["bdyMaskCell"][:]).astype(np.int64)
            mask_edge = np.asarray(base["bdyMaskEdge"][:]).astype(np.int64)
            if mask_cell.max() > 0:
                from .regional_v841 import N_RELAX_ZONE, N_SPEC_ZONE
                cells, edges = rim_weights(mask_cell), rim_weights(mask_edge)
                rim = {"tapered": True, "n_relax_zone": N_RELAX_ZONE, "n_spec_zone": N_SPEC_ZONE,
                       "weights_by_bdy_mask": {str(m): float(rim_weights(np.array([m]))[0])
                                               for m in range(0, int(mask_cell.max()) + 1)},
                       "cells_by_weight": {f"{w:.6f}": int(n) for w, n in zip(*np.unique(cells, return_counts=True))},
                       "interior_cells": int((cells == 1.0).sum()), "cells": int(cells.size)}
    if block_bytes is None:
        free, _total = cp.cuda.runtime.memGetInfo()
        block_bytes = int(max(64 << 20, min(free // 2, 4 << 30)))
    n = len(members)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    facts: dict[str, Any] = {
        "schema": SCHEMA, "analysis": str(analysis), "start_time": start_time, "humidity": humidity,
        "members": len(members), "fields": {name: FIELD_KINDS[name] for name in fields}, "inherited": inherited,
        "rim": rim, "device": {"name": device["name"].decode() if isinstance(device["name"], bytes) else str(device["name"]),
                               "block_bytes": block_bytes},
        "spread_before": {}, "spread_after": {}, "spread_interior_before": {}, "spread_interior_after": {},
        "increment_rms": [{} for _ in members], "boundary_frames": [None] * n,
    }
    for target in outputs:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(analysis, target)
    from contextlib import ExitStack
    with ExitStack() as stack:
        base = stack.enter_context(Dataset(analysis))
        sources = [stack.enter_context(Dataset(path)) for path in members]
        results = [stack.enter_context(Dataset(path, "r+")) for path in outputs]
        for dataset in (base, *sources, *results):
            dataset.set_auto_mask(False)
        for name in fields:
            kind = FIELD_KINDS[name]
            ratio = kind == "count" or (kind == "water" and humidity == "relative")
            nonnegative = kind in WATER_KINDS
            field = _Field(cp, name, [base[name], *[ds[name] for ds in sources]], ["the analysis", *labels])
            per_row = max(1, field.row_values * 8 * (2 * n + 6))
            step = max(1, int(block_bytes // per_row))
            sums = {"before": 0.0, "after": 0.0, "interior_before": 0.0, "interior_after": 0.0}
            counts = {"all": 0, "interior": 0}
            increments = [0.0] * n
            for start in range(0, field.rows, step):
                stop = min(field.rows, start + step)
                a = field.read(0, start, stop)
                xs = [field.read(i + 1, start, stop) for i in range(n)]
                if ratio or (nonnegative and humidity == "relative"):
                    xs = [cp.maximum(x, 0.0) for x in xs]
                    a = cp.maximum(a, 0.0)
                mean = cp.zeros_like(a)
                for x in xs:
                    mean += x / n
                weight = _weights_for(cp, field, cells, edges, start, stop)
                share = _updraft_share(cp, a, xs, mean) if name == "w" else None
                finals = []
                for i, x in enumerate(xs):
                    if ratio:
                        lean = 0.0 if name in PLAIN_RATIO else a
                        total = mean + lean
                        quotient = cp.ones_like(x)
                        positive = total > 0
                        quotient[positive] = (x + lean)[positive] / total[positive]
                        full = a * quotient
                    elif share is not None:
                        full = cp.where(share < 1.0, a + share * (x - mean), a + x - mean)
                    else:
                        full = a + x - mean
                    if weight is not None:
                        final = cp.where(weight >= 1.0, full, cp.where(weight <= 0.0, x, x + weight * (full - x)))
                    else:
                        final = full
                    _check(cp, name, kind, final, labels[i], humidity)
                    finals.append(final)
                    increments[i] += float(((final - x) ** 2).sum())
                    results[i][name][field.index(start, stop)] = cp.asnumpy(final).astype(
                        results[i][name].dtype, copy=False)
                after_mean = cp.zeros_like(a)
                for final in finals:
                    after_mean += final / n
                inside = None if weight is None else cp.broadcast_to(weight >= 1.0, a.shape)
                for x, final in zip(xs, finals):
                    d0, d1 = (x - mean) ** 2, (final - after_mean) ** 2
                    sums["before"] += float(d0.sum())
                    sums["after"] += float(d1.sum())
                    if inside is not None:
                        sums["interior_before"] += float(d0[inside].sum())
                        sums["interior_after"] += float(d1[inside].sum())
                # n - 1, as in the forecast's own spread files.
                counts["all"] += int(a.size) * (n - 1)
                counts["interior"] += (int(inside.sum()) if inside is not None else int(a.size)) * (n - 1)
                del a, xs, finals, mean, after_mean
            facts["spread_before"][name] = (sums["before"] / max(1, counts["all"])) ** 0.5
            facts["spread_after"][name] = (sums["after"] / max(1, counts["all"])) ** 0.5
            if cells is not None:
                facts["spread_interior_before"][name] = (sums["interior_before"] / max(1, counts["interior"])) ** 0.5
                facts["spread_interior_after"][name] = (sums["interior_after"] / max(1, counts["interior"])) ** 0.5
            values = field.rows * field.row_values
            for i in range(n):
                facts["increment_rms"][i][name] = (increments[i] / max(1, values)) ** 0.5
        for source, result in zip(sources, results):
            for name in inherited:
                variable = source[name]
                target = result.createVariable(name, variable.datatype, variable.dimensions)
                target.setncatts({key: variable.getncattr(key) for key in variable.ncattrs() if key != "_FillValue"})
                target[:] = variable[:]
            words = {
                "ensemble_recenter": "analysis + member - ensemble mean; coupled cold start rebuilt by hex"
                                     + ("; vapour: analysis * member / ensemble mean; cloud, rain and snow: "
                                        "analysis * (member + analysis) / (ensemble mean + analysis)"
                                        if humidity == "relative" else "")
                                     + ("; number concentrations: the same ratio as cloud, aerosols the same as vapour"
                                        if any(FIELD_KINDS[f] == "count" for f in fields) else ""),
                "ensemble_recenter_fields": ",".join(fields),
                "ensemble_inherited_fields": ",".join(inherited),
                "ensemble_recenter_rim": ("increment tapered to zero over the boundary zone (bdyMaskCell/bdyMaskEdge)"
                                          if rim["tapered"] else "none"),
            }
            words.update(attributes or {})
            for key, value in words.items():
                result.setncattr(key, value)
    for i, pair in enumerate(lbc_frames):
        if pair is not None:
            facts["boundary_frames"][i] = recentre_boundary_frame(
                cp, members[i], outputs[i], Path(pair[0]), Path(pair[1]), fields, labels[i], humidity)
    facts["seconds"] = round(time.monotonic() - started, 3)
    return facts


def _updraft_share(cp, a, xs, mean):
    """The share of the members' vertical-wind departures that is kept at each point (1 almost everywhere): the largest
    for which no result passes the strongest up- or downdraft of the analysis and the members there by more than
    :data:`W_MARGIN`.  One share for all members, so the mean of the results is still the analysis."""
    top, low = a, a
    for x in xs:
        top, low = cp.maximum(top, x), cp.minimum(low, x)
    share = cp.ones_like(a)
    for x in xs:
        step = x - mean
        room = cp.where(step > 0, top + W_MARGIN - a, a - low + W_MARGIN)
        size = cp.abs(step)
        share = cp.where(size > room, cp.minimum(share, room / cp.where(size > 0, size, 1.0)), share)
    return share


def _check(cp, name: str, kind: str, value, label: str, humidity: str) -> None:
    bad = int((~cp.isfinite(value)).sum())
    if bad:
        raise RecentreRefusal(f"recenter {name} produces {bad} nonfinite values in {label}")
    if kind in WATER_KINDS:
        bad, rule = int((value < 0).sum()), "below zero"
    elif kind == "positive":
        bad, rule = int((value <= 0).sum()), "at or below zero"
    elif kind == "fraction":
        bad, rule = int(((value < 0) | (value > 1)).sum()), "outside 0..1"
    else:
        return
    if bad:
        hint = ("; --recenter-humidity relative takes the perturbation as a ratio"
                if kind == "water" and humidity != "relative" else "")
        raise RecentreRefusal(f"recenter {name} produces nonphysical values ({bad} {rule} in {label}); "
                              f"clipping would alter covariance{hint}")


def recentre_boundary_frame(cp, member: Path, recentred: Path, frame: Path, output: Path, fields: Sequence[str],
                            label: str, humidity: str) -> dict[str, Any]:
    """The member's boundary frame at the start time plus the same increment its start took (``lbc_<field>``)."""
    import numpy as np
    from netCDF4 import Dataset

    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(frame, output)
    moved, before_gap = [], {}
    with Dataset(member) as old, Dataset(recentred) as new, Dataset(output, "r+") as lbc:
        for dataset in (old, new, lbc):
            dataset.set_auto_mask(False)
        clock = _clock(lbc) if "xtime" in lbc.variables else None
        if clock is not None and clock != _clock(old):
            raise RecentreRefusal(f"{frame} is the boundary frame of {clock}, not of the start {_clock(old)}")
        mask = None
        if "bdyMaskCell" in old.variables:
            mask = {"nCells": np.asarray(old["bdyMaskCell"][:]) > 0, "nEdges": np.asarray(old["bdyMaskEdge"][:]) > 0}
        for name in fields:
            key = f"lbc_{name}"
            if key not in lbc.variables:
                continue
            if lbc[key].shape != old[name].shape:
                raise RecentreRefusal(f"{frame} {key} has shape {lbc[key].shape}; the start's {name} has "
                                      f"{old[name].shape}")
            x = cp.asarray(np.asarray(old[name][:])).astype(cp.float64)
            y = cp.asarray(np.asarray(new[name][:])).astype(cp.float64)
            b = cp.asarray(np.asarray(lbc[key][:])).astype(cp.float64)
            if mask is not None:
                axis = _spatial_axis(old[name].dimensions)
                shape = [1] * x.ndim
                shape[axis] = x.shape[axis]
                rim = cp.broadcast_to(cp.asarray(mask[old[name].dimensions[axis]]).reshape(shape), x.shape)
                before_gap[name] = float(cp.abs(b - x)[rim].max()) if bool(rim.any()) else 0.0
            kind = FIELD_KINDS[name]
            if kind == "count" or (kind == "water" and humidity == "relative"):
                if name in PLAIN_RATIO:
                    # The start moved by a factor (final / member >= 0): the frame takes the same factor, so it stays
                    # non-negative; where the member held none, the same amount is added.
                    held = x > 0
                    value = cp.where(held, b * (y / cp.where(held, x, 1.0)), b + (y - x))
                else:
                    # The frame takes the amount the start took, never below zero.  Its rain need not be the start's
                    # (edges of another model, a start some hours into its forecast): by the start's factor 1e-9 kg/kg
                    # in the start and 0.01 g/kg in the frame gave 10 kg of rain per kg of air.
                    value = cp.maximum(b + (y - x), 0.0)
            else:
                value = b + (y - x)
            _check(cp, key, kind, value, f"{label}'s boundary frame", humidity)
            lbc[key][:] = cp.asnumpy(value).astype(lbc[key].dtype, copy=False)
            moved.append(key)
        lbc.setncattr("ensemble_recenter", "the start's recentre increment added (tapered over the boundary zone)")
    return {"frame": str(frame), "recentred": str(output), "fields": moved, "start_time": clock,
            "max_abs_frame_minus_start_on_boundary_zone": before_gap}


# ---------------------------------------------------------------------------------------------------------------------
# an ensemble
# ---------------------------------------------------------------------------------------------------------------------
def read_ensemble(run: str | Path) -> dict[str, Any]:
    run = Path(run)
    path = run / "ensemble.json" if run.is_dir() else run
    if not path.is_file():
        raise RecentreRefusal(f"{path}: no ensemble.json; recentre reads the members a region or global ensemble "
                              "wrote (woof hex regional --members, woof hex global --members)")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") not in ENSEMBLE_SCHEMAS:
        raise RecentreRefusal(f"{path}: schema {record.get('schema')!r} is not one of {', '.join(ENSEMBLE_SCHEMAS)}")
    record["_path"] = str(path.resolve())
    return record


def member_key(member: Mapping[str, Any]) -> str:
    return str(member.get("key") or member.get("run_id"))


def reseal_ready_marker(frame: Path) -> str | None:
    """Rewrite a recentred boundary frame's ready marker (``<frame>.ready.json``, woof.hex.lbc_producer) with the new
    size and SHA-256; the marker's path, schema and valid time stay.  The forecast admits a frame only when its bytes
    match that marker (woof.hex.lbc_stream.checked_marker).  THE BREAKAGE THIS PREVENTS (real case, 2026-12-07):
    ``regional --members 1-3 --recenter-on A`` recentred every member and then every forecast refused with
    "lbc.2026-12-07_00.00.00.nc.ready.json: complete-file hash mismatch".  A frame with no marker (a boundary
    folder written by ``woof hex lbc`` alone) is left as it is.  The marker is written to a new file and renamed over
    the old one, so a marker hard-linked into another folder is never changed through the link."""
    marker = frame.with_name(frame.name + ".ready.json")
    if not marker.is_file():
        return None
    document = json.loads(marker.read_text(encoding="utf-8"))
    digest = sha256(frame)
    if document.get("sha256") == digest and document.get("bytes") == frame.stat().st_size:
        return str(marker)
    document.update(bytes=frame.stat().st_size, sha256=digest)
    temporary = marker.with_name(marker.name + ".recentre-partial")
    temporary.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, marker)
    return str(marker)


def prepared(member: Mapping[str, Any], lost: set[str]) -> bool:
    """A member with a start on disk that no stage lost.  ensemble.json's ``missing`` list names the lost members; a
    member's ``outcome`` cannot say it, because regional_ensemble.Record writes "missing" for every member until its
    forecast ran, and this stage runs before the forecasts.  THE BREAKAGE THIS PREVENTS (real case, 2026-12-07):
    ``regional --members 1-3 --recenter-on A`` prepared m001 and m002 and the recentre stage refused with "lists 0"."""
    # A member that reads another member's start (a generated member of a deterministic row) is that start again: it
    # is counted once and moved once, with the member that owns it.
    if member.get("start_from"):
        return False
    return (member_key(member) not in lost and not member.get("missing") and bool(member.get("init"))
            and Path(member["init"]).is_file())


def recentred_on(member: Mapping[str, Any], analysis_sha256: str | None = None) -> str | None:
    """``<analysis file> (sha256 <12 hex>)`` when the member's start is the one its last recentre wrote (and, given
    ``analysis_sha256``, a recentre on that analysis), else None.  A member with no recentre receipt costs one failed
    read.  THE BREAKAGE THIS PREVENTS (2026-12-07, real case): a recentred member's forecast
    named its start "RRFS v1 ensemble member (REFS) ... 2026-12-07T00" with no word of the recentre, so modified data
    read as the published member; and ``regional --members ... --recenter-on A --stage forecast`` after a preparation
    with ``--skip recentre`` would have run members no recentre had touched under a command that says they were."""
    init, work = member.get("init"), member.get("start_dir") or member.get("work_dir")
    if not (init and work):
        return None
    try:
        receipt = json.loads((Path(work) / "recentre" / "recentre-receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if analysis_sha256 is not None and receipt.get("analysis_sha256") != analysis_sha256:
        return None
    if not Path(init).is_file() or receipt.get("init_sha256_after") != sha256(init):
        return None
    return f"{Path(str(receipt.get('analysis'))).name} (sha256 {str(receipt.get('analysis_sha256'))[:12]})"


def lbc_frame(lbc_dir: str | Path | None, start_time: str) -> Path | None:
    """The boundary frame of ``start_time`` (YYYY-MM-DD_hh:mm:ss) in a member's boundary folder."""
    if not lbc_dir:
        return None
    path = Path(lbc_dir) / f"lbc.{start_time.replace(':', '.')}.nc"
    if not path.is_file():
        raise RecentreRefusal(f"{lbc_dir} has no boundary frame at the start {start_time} ({path.name}); "
                              "a recentred start needs its first boundary frame recentred with it")
    return path


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".linking")
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copy2(source, temporary)
    os.replace(temporary, target)


def _keep(current: Path, kept: Path, recentred_sha: str | None, key: str, what: str) -> None:
    """Keep the member's own file in ``kept``: a first recentre links it; a later one starts from it again.

    A file the door rebuilt after an earlier recentre (neither the kept file nor that recentre's output) is the
    member's new own state and replaces the kept one.  THE BREAKAGE THIS PREVENTS: a rerun of the init stage after a
    recentre would otherwise be recentred from the stale kept start."""
    if not current.is_file():
        raise RecentreRefusal(f"member {key}: {what} {current} is missing")
    if not kept.is_file():
        _link_or_copy(current, kept)
        return
    if os.path.samefile(current, kept):
        return
    now = sha256(current)
    if now == recentred_sha or now == sha256(kept):
        return
    _link_or_copy(current, kept)


def recentre_ensemble(run: str | Path, analysis: str | Path, *, humidity: str = "relative", taper: bool = True,
                      note: Callable[[str], None] = print) -> dict[str, Any]:
    """Recentre every member that ran in RUN/ensemble.json on ``analysis``, in place, with a receipt per member."""
    from netCDF4 import Dataset

    record = read_ensemble(run)
    run = Path(record["_path"]).parent
    analysis = Path(analysis).resolve()
    if not analysis.is_file():
        raise RecentreRefusal(f"--recenter-on {analysis}: no such file")
    lost = {member_key(m) for m in record.get("missing") or [] if isinstance(m, Mapping)}
    members = [m for m in record.get("members", []) if prepared(m, lost)]
    if len(members) < 2:
        raise RecentreRefusal(f"recentre needs at least two members to take a spread from; {record['_path']} lists "
                              f"{len(members)} prepared (a start on disk, not in its missing list)")
    require_gpu()       # before any file of a member is touched
    analysis_sha = sha256(analysis)
    with Dataset(analysis) as base:
        if "xtime" not in base.variables:
            raise RecentreRefusal(f"{analysis} is not a hex init: it lacks xtime")
        start_time = _clock(base)
    plans, dirs = [], {}
    for member in members:
        key = member_key(member)
        init = Path(member["init"]).resolve()
        work = Path(member.get("work_dir") or init.parent.parent).resolve()
        lbc_dir = member.get("lbc_dir")
        if lbc_dir:
            lbc_dir = str(Path(lbc_dir).resolve())
            if lbc_dir in dirs:
                raise RecentreRefusal(f"members {dirs[lbc_dir]} and {key} share the boundary folder {lbc_dir}; "
                                      "recentring one's first frame would recentre the other's")
            dirs[lbc_dir] = key
        keep = work / "recentre" / "before"
        receipt = work / "recentre" / "recentre-receipt.json"
        try:
            old = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        kept_init = keep / "init.nc"
        _keep(init, kept_init, old.get("init_sha256_after"), key, "start")
        frame = lbc_frame(lbc_dir, start_time) if lbc_dir else None
        kept_frame = None
        if frame is not None:
            kept_frame = keep / frame.name
            _keep(frame, kept_frame, (old.get("boundary_frame") or {}).get("sha256_after"), key, "boundary frame")
        plans.append({"key": key, "init": init, "work": work, "kept_init": kept_init, "frame": frame,
                      "kept_frame": kept_frame, "partial": work / "recentre" / "init.partial.nc",
                      "partial_frame": (work / "recentre" / (frame.name + ".partial")) if frame else None,
                      "receipt": receipt, "old": old})
    keys = [p["key"] for p in plans]
    reused = [plan["key"] for plan in plans
              if plan["old"].get("analysis_sha256") == analysis_sha and plan["old"].get("humidity") == humidity
              and plan["old"].get("member_keys") == keys and plan["old"].get("taper", True) == taper
              and sha256(plan["init"]) == plan["old"].get("init_sha256_after")
              and (plan["frame"] is None
                   or sha256(plan["frame"]) == (plan["old"].get("boundary_frame") or {}).get("sha256_after"))]
    if len(reused) == len(plans):
        for plan in plans:      # a run recentred before its markers were resealed is admitted by the forecast now
            if plan["frame"] is not None:
                reseal_ready_marker(plan["frame"])
        note(f"recentre: {len(plans)} members already recentred on {analysis} ({humidity} humidity)")
        return {"schema": SCHEMA, "reused": True, "members": reused, "analysis": str(analysis)}
    note(f"recentre: {len(plans)} members on {analysis} ({humidity} humidity, rim taper "
         f"{'on' if taper else 'off'})")
    shas_before = {plan["key"]: sha256(plan["kept_init"]) for plan in plans}
    try:
        facts = recentre_files([p["kept_init"] for p in plans], analysis, [p["partial"] for p in plans],
                               humidity=humidity, taper=taper,
                               lbc_frames=[(p["kept_frame"], p["partial_frame"]) if p["frame"] else None
                                           for p in plans],
                               labels=[f"member {p['key']}" for p in plans],
                               attributes={"ensemble_recenter_analysis_sha256": analysis_sha})
    except BaseException:
        # THE BREAKAGE THIS PREVENTS (real case): a refused recentre (--recenter-humidity
        # specific, qv below zero) left an analysis-sized init.partial.nc in every member's recentre folder.
        for plan in plans:
            for partial in (plan["partial"], plan["partial_frame"]):
                if partial is not None:
                    Path(partial).unlink(missing_ok=True)
        raise
    sealed = {}
    for plan in plans:
        os.replace(plan["partial"], plan["init"])
        if plan["frame"] is not None:
            os.replace(plan["partial_frame"], plan["frame"])
            sealed[plan["key"]] = reseal_ready_marker(plan["frame"])
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {"schema": SCHEMA, "ensemble": record["_path"], "analysis": str(analysis),
               "analysis_sha256": analysis_sha, "humidity": humidity, "taper": taper,
               "start_time": facts["start_time"],
               "fields": facts["fields"], "inherited": facts["inherited"], "rim": facts["rim"],
               "device": facts["device"], "seconds": facts["seconds"], "finished_utc": stamp,
               "spread_before": facts["spread_before"], "spread_after": facts["spread_after"],
               "spread_interior_before": facts["spread_interior_before"],
               "spread_interior_after": facts["spread_interior_after"], "members": []}
    for i, plan in enumerate(plans):
        receipt = {"schema": SCHEMA, "key": plan["key"], "member_keys": keys, "taper": taper,
                   "analysis": str(analysis), "analysis_sha256": analysis_sha, "humidity": humidity,
                   "start_time": facts["start_time"], "init": str(plan["init"]),
                   "init_sha256_before": shas_before[plan["key"]], "init_sha256_after": sha256(plan["init"]),
                   "kept": str(plan["kept_init"]), "fields": facts["fields"], "inherited": facts["inherited"],
                   "rim": facts["rim"], "increment_rms": facts["increment_rms"][i],
                   "boundary_frame": facts["boundary_frames"][i], "device": facts["device"], "finished_utc": stamp}
        if plan["frame"] is not None:
            receipt["boundary_frame"]["recentred"] = str(plan["frame"])     # the frame in place, not its partial
            receipt["boundary_frame"]["ready_marker"] = sealed.get(plan["key"])
            receipt["boundary_frame"]["sha256_before"] = sha256(plan["kept_frame"])
            receipt["boundary_frame"]["sha256_after"] = sha256(plan["frame"])
        plan["receipt"].write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        summary["members"].append({"key": plan["key"], "receipt": str(plan["receipt"]), "init": str(plan["init"])})
    (run / "recentre-receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    note(f"recentre: {len(plans)} members done in {facts['seconds']:.1f} s on {facts['device']['name']}; "
         f"receipt {run / 'recentre-receipt.json'}")
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# the doors
# ---------------------------------------------------------------------------------------------------------------------
def humidity_word(text: str) -> str:
    """``relative`` or ``specific``; ``additive``, the word ``ensemble`` used, is ``specific``."""
    return {"additive": "specific"}.get(str(text), str(text))


def add_recentre_arguments(parser: argparse.ArgumentParser) -> None:
    """``--recenter-on`` and ``--recenter-humidity`` for a door that runs an ensemble (woof hex regional)."""
    group = parser.add_argument_group("recentre (experimental, opt-in)")
    group.add_argument("--recenter-on", type=Path, default=None, metavar="INIT.nc",
                       help="experimental: recentre every member's start on this analysis (a hex init on the same "
                            "mesh and start time): analysis plus member minus the members' mean, on the GPU, the "
                            "increment tapered to zero over the boundary zone; needs --members")
    group.add_argument("--recenter-humidity", type=humidity_word, choices=HUMIDITY, default=None,
                       help="with --recenter-on: vapour, cloud and snow move as a ratio (relative, "
                            "the default; never negative) or additively (specific; a negative member is refused)")


def check_arguments(args: argparse.Namespace, *, start_time: str | None = None) -> None:
    """Refuse before any download or mesh: the option pair is used alone or the analysis is not a start."""
    analysis = getattr(args, "recenter_on", None)
    humidity = getattr(args, "recenter_humidity", None)
    if analysis is None:
        if humidity is not None:
            # THE BREAKAGE: the command line would say the members were recentred as a ratio while nothing was.
            raise RecentreRefusal(f"--recenter-humidity {humidity} sets how --recenter-on recentres the members; "
                                  "without --recenter-on nothing is recentred")
        return
    if not getattr(args, "members", None):
        raise RecentreRefusal("--recenter-on recentres an ensemble on an analysis; give --members (one member "
                              "recentred on its own mean is the analysis itself)")
    path = Path(analysis)
    if not path.is_file():
        raise RecentreRefusal(f"--recenter-on {path}: no such file")
    from netCDF4 import Dataset
    try:
        with Dataset(path) as ds:
            lacking = [name for name in REQUIRED + IDENTITY if name not in ds.variables]
            clock = _clock(ds) if "xtime" in ds.variables else None
    except OSError as error:
        raise RecentreRefusal(f"--recenter-on {path} is not a netCDF start ({error})") from None
    if lacking:
        raise RecentreRefusal(f"--recenter-on {path} is not a hex init (it lacks {', '.join(lacking)}); give the "
                              "init.nc a door wrote on this run's mesh")
    if start_time is not None and clock != start_time:
        raise RecentreRefusal(f"--recenter-on {path} is valid at {clock}; this run starts at {start_time}")


def recentre_stage(run: str | Path, args: argparse.Namespace, note: Callable[[str], None] = print) -> dict[str, Any]:
    """The region ensemble's ``recentre`` stage: after every member's init and boundaries, before the forecasts."""
    started = time.monotonic()
    summary = recentre_ensemble(run, args.recenter_on, humidity=args.recenter_humidity or "relative", note=note)
    return {"returncode": 0, "seconds": round(time.monotonic() - started, 2),
            "receipt": str(Path(run) / "recentre-receipt.json"), "reused": bool(summary.get("reused"))}


def run_recentre(args: argparse.Namespace) -> int:
    try:
        recentre_ensemble(args.ensemble, args.analysis, humidity=args.recenter_humidity,
                          taper=not args.no_rim_taper)
    except EnsembleRefusal as error:
        print(f"woof hex recentre: {error}", flush=True)
        return 2
    return 0


def add_recentre_parser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "recentre", help="experimental: recentre an ensemble's starts on a supplied analysis (GPU; rim taper on "
                         "limited-area meshes)",
        description="Every member that ran in RUN/ensemble.json becomes analysis + (member - mean), in place; its "
                    "own start and first boundary frame are kept in <member>/recentre/before and a receipt is "
                    "written per member.")
    parser.add_argument("--analysis", type=Path, required=True, metavar="INIT.nc",
                        help="a hex init on the members' mesh at their start time")
    parser.add_argument("--ensemble", type=Path, required=True, metavar="RUN",
                        help="an ensemble's work folder (its ensemble.json) or the ensemble.json itself")
    parser.add_argument("--recenter-humidity", "--humidity", dest="recenter_humidity", type=humidity_word, choices=HUMIDITY,
                        default="relative", help="vapour, cloud and snow as a ratio (relative, default) "
                                                 "or additively (specific)")
    parser.add_argument("--no-rim-taper", action="store_true",
                        help="recentre the boundary zone fully too (a limited-area member then starts on the "
                             "analysis in its specified rows while its boundary frame is recentred to match)")
    parser.set_defaults(handler=run_recentre)


__all__ = ["FIELD_KINDS", "HUMIDITY", "RecentreRefusal", "SCHEMA", "add_recentre_arguments", "add_recentre_parser",
           "check_arguments", "recentre_boundary_frame", "recentre_ensemble", "recentre_files", "recentre_stage",
           "recentred_on",
           "require_gpu", "reseal_ready_marker", "rim_weights"]

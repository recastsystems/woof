"""Resident ensemble reductions with an explicit output allocation ledger.

Only these product kernels reduce across members. Forecast arrays are const
inputs and never become reduction scratch. Statistics accumulate in double,
then store float32. Spread is sample standard deviation (ddof=1); one member
has zero spread. Any nonfinite member masks the aggregate cell rather than
silently changing the probability denominator. Paintball stores membership
bits; spaghetti stores the four threshold crossings of each raster cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod
from operator import index
import re

import numpy as np

from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan, BatchStorage
from woof.certify.kernel_manifest import record_module
from woof.ensemble.batch_storage import _positive_count as _positive_int

PRODUCT_CONTRACT = "gpuwm-resident-ensemble-products.v1"
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")

# Units are part of the threshold identity, never inferred from magnitude.
# QPF inputs are rolling accumulations supplied by RainWindowHistory.
DEFAULT_THRESHOLDS = {
    "qpf_1h": ("mm", (1.0, 5.0, 10.0, 25.0)),
    "qpf_3h": ("mm", (5.0, 10.0, 25.0, 50.0)),
    "qpf_6h": ("mm", (10.0, 25.0, 50.0, 100.0)),
    "wind10": ("m s-1", (10.0, 15.0, 20.0, 25.0)),
    "gust": ("m s-1", (15.0, 20.0, 25.0, 30.0)),
    "refl": ("dBZ", (20.0, 35.0, 40.0, 50.0)),
    "temperature2": ("K", (273.15, 303.15, 308.15)),
    "dewpoint2": ("K", (273.15, 293.15, 298.15)),
    "rain_total": ("mm", (25.0,)),
    "uh": ("m2 s-2", (75.0,)),
    # 0-1 km UH runs far weaker than 0-3 km (2024-05-06 outbreak, 3 km: 0-1 km peaked near 20 m2 s-2,
    # 0-3 km near 270), so 25/50/75 left its probability maps empty; 10/20/40 as the map contours.
    "uh01": ("m2 s-2", (10.0, 20.0, 40.0)),
    "uh02": ("m2 s-2", (25.0, 50.0, 75.0)),
    "uh03": ("m2 s-2", (25.0, 50.0, 75.0)),
    "humidity2": ("%", (15.0, 20.0, 30.0)),
    "visibility": ("m", (1000.0, 400.0)),
    "temperature2_below_freezing": ("K", (273.15,)),
    "freezing_rain_rate": ("mm h-1", (0.1, 1.0, 5.0)),
    "freezing_rain_total": ("mm", (1.0, 5.0, 10.0)),
    "ice_accretion": ("mm", (2.54, 6.35, 12.7)),
    "ice_accretion_horizontal": ("mm", (2.54, 6.35, 12.7)),
}

#: The experimental ensemble winter types (3.0.15, opt-in): drawn only when a request names the field in its
#: ``thresholds`` or the products carry the ``experimental`` keyword (woof.ensemble.production.products_experimental).
#: WHAT BREAKAGE THIS PREVENTS: a new capability on by default; with these in DEFAULT_THRESHOLDS every ensemble run drew
#: the winter-type maps and kept their member histories, where 3.0.14 drew DEFAULT_THRESHOLDS alone.
EXPERIMENTAL_THRESHOLDS = {
    # Snow, sleet and rain by type (ensemble/precip_type.py; 23 Nov 2026: an ensemble showed freezing rain and no
    # snow or sleet). Snow depths are mm of snow at 1, 2, 4, 6, 8 and 12 in, the advisory and warning
    # amounts forecasters brief (the hex route's snow fields use 1, 4, 8 and 12 in: rustwx-calc EXCEEDANCE_MM);
    # liquid amounts at 0.1, 0.25, 0.5 and 1 in; sleet (liquid) from a trace (0.01 in) to 0.5 in, the ice-accretion
    # ladder's 0.1/0.25/0.5 in; a type's chance is its members' share at the valid time (flag 0/1, >= 0.5).
    "snow_10to1_total": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)),
    "snow_kuchera_total": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)),
    "snow_nbm_total": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)),
    "snow_liquid_total": ("mm", (2.54, 6.35, 12.7, 25.4)),
    "ice_pellets_total": ("mm", (0.254, 2.54, 6.35, 12.7)),
    "rain_liquid_total": ("mm", (2.54, 12.7, 25.4)),
    "ptype_snow": ("1", (0.5,)),
    "ptype_ice_pellets": ("1", (0.5,)),
    "ptype_freezing_rain": ("1", (0.5,)),
    "ptype_rain": ("1", (0.5,)),
    # The land model's own snowfall (RUC SNOWFALLAC) on the snow ladder, and standing snow depth at 1, 6 and 12 in.
    "snow_model_total": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)),
    "snow_depth": ("mm", (25.4, 152.4, 304.8)),
    # The single run's 24 h snowfalls and snow depth change (ens-ptype check r3, defect 6), on the same ladders.
    "snow_10to1_24h": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)),
    "snow_kuchera_24h": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)),
    "snow_nbm_24h": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)),
    "snow_model_24h": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)),
    "snow_depth_change": ("mm", (25.4, 152.4, 304.8)),
}

#: Every field a request may name: the default set and the experimental winter types.
PRODUCT_THRESHOLDS = {**DEFAULT_THRESHOLDS, **EXPERIMENTAL_THRESHOLDS}

#: Heavy-rain amounts (experimental, opt-in: `woof ensemble-products --members LIST.json --heavy-rain`) beside the default
#: table's: 2 in within an hour, 2 to 12 in since the start, 1 to 8 in over 24 h and 1 to 12 in over 48 h, the amounts
#: flood warnings are written in. The default table stops at 25 mm since the start (its rolling windows at 25, 50 and
#: 100 mm) and has no window longer than 6 h.
HEAVY_RAIN_THRESHOLDS = {
    "qpf_1h": ("mm", (50.8,)),
    "qpf_24h": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2)),
    "qpf_48h": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 254.0, 304.8)),
    "rain_total": ("mm", (50.8, 101.6, 152.4, 203.2, 254.0, 304.8)),
}


def with_heavy_rain_products(requests):
    """The same requests with :data:`HEAVY_RAIN_THRESHOLDS`: its amounts join a field already asked for, above that
    field's own, and its 24 h and 48 h windows join the set. Every other request is returned as the same object."""
    from dataclasses import replace
    requests = tuple(requests)
    asked = {request.field for request in requests}
    out = []
    for request in requests:
        units, amounts = HEAVY_RAIN_THRESHOLDS.get(request.field, (request.units, ()))
        if units != request.units:
            raise ValueError(f"{request.field} is asked in {request.units}; its heavy-rain amounts are in {units}")
        have = set(request.thresholds)
        new = tuple(value for value in amounts if float(np.float32(value)) not in have)
        out.append(replace(request, thresholds=request.thresholds + new) if new else request)
    out += [FieldProducts(field, units, amounts, paintball=True, spaghetti=True, postage_stamp=True)
            for field, (units, amounts) in HEAVY_RAIN_THRESHOLDS.items() if field not in asked]
    return tuple(out)


DEFAULT_COMPARISONS = {"visibility": "lt", "temperature2_below_freezing": "lt", "ice_accretion": "gt", "ice_accretion_horizontal": "gt"}

#: Ensemble percentile maps (experimental, opt-in through the `percentile` products keyword: production.products_percentile):
#: the low and high cases of rain, 10 m wind and gust beside the mean. The levels are percent; the 50th is the median.
#: Definition (batch_products._PERCENTILE_SOURCE and rw-wrfbatch ensemble_reduce.rs, one arithmetic): numpy's default
#: percentile ("linear", Hyndman and Fan type 7) across the members of each cell; with unequal member weights the
#: weighted form in _PERCENTILE_SOURCE's comment, which is type 7 when the weights are equal. A cell where any member is
#: not finite is NaN, as the mean, minimum and maximum are.
PERCENTILE_LEVELS = (10.0, 25.0, 50.0, 75.0, 90.0)
PERCENTILE_FIELDS = ("qpf_1h", "qpf_3h", "qpf_6h", "rain_total", "wind10", "gust")
#: An hour's percentiles are made only from at least this many members (spool._finish); below it the hour lists them
#: unavailable. Since 13 Dec 2026: with fewer, a 10th percentile is an interpolation between
#: two or three members.
PERCENTILE_MIN_MEMBERS = 5


def with_percentile_products(requests, *, levels=PERCENTILE_LEVELS, fields=PERCENTILE_FIELDS):
    """The same requests with ``levels`` attached to the fields of the percentile table.

    A request that already names its own levels, and every other field's request, is returned as the same object, so
    its manifest identity and allocations do not change.
    """
    from dataclasses import replace
    return tuple(replace(r, percentiles=tuple(levels)) if r.field in fields and not r.percentiles else r
                 for r in requests)


def with_percentiles(requests, levels=PERCENTILE_LEVELS):
    """:func:`with_percentile_products` for the table's six fields (the name the hex door calls)."""
    return with_percentile_products(requests, levels=levels)


def default_product_requests(available_fields, *, thresholds=None, comparison=None, postage_stamp=True,
                             experimental=False, percentile=False):
    """Resolve the headline threshold table without changing diagnostic units.

    The production viewer and ensemble field catalog own the field identities.
    Threshold overrides are float32 values in the declared stored units. This
    function returns both requests and unavailable headline identities so the
    manifest can state what a physics option or incomplete time window lacks.

    The table is DEFAULT_THRESHOLDS; an experimental field (EXPERIMENTAL_THRESHOLDS) joins it when ``experimental``
    is true or ``thresholds`` names it.
    """
    available = set(available_fields)
    overrides = dict(thresholds or {})
    unknown = set(overrides) - set(PRODUCT_THRESHOLDS)
    if unknown:
        raise ValueError(f"threshold overrides name unknown diagnostics: {sorted(unknown)}")
    if comparison is None:
        comparisons = {}
    elif isinstance(comparison, str):
        comparisons = dict.fromkeys(PRODUCT_THRESHOLDS, comparison)
    elif isinstance(comparison, dict):
        comparisons = dict(comparison)
    else:
        raise ValueError("ensemble comparison must be ge, gt, le, lt or a field-to-comparison table")
    if set(comparisons) - set(PRODUCT_THRESHOLDS):
        raise ValueError(f"comparison overrides name unknown diagnostics: {sorted(set(comparisons) - set(PRODUCT_THRESHOLDS))}")
    if any(value not in ("ge", "gt", "le", "lt") for value in comparisons.values()):
        raise ValueError("ensemble comparison values must be ge, gt, le or lt")
    table = {field: row for field, row in PRODUCT_THRESHOLDS.items()
             if field in DEFAULT_THRESHOLDS or experimental or field in overrides}
    requests = tuple(FieldProducts(field, units, tuple(overrides.get(field, values)),
                                   comparison=comparisons.get(field, DEFAULT_COMPARISONS.get(field, "ge")),
                                   paintball=True, spaghetti=True, postage_stamp=postage_stamp)
                     for field, (units, values) in table.items()
                     if field in available)
    if percentile:
        requests = with_percentile_products(requests)
    unavailable = tuple(field for field in table if field not in available)
    return requests, unavailable


@dataclass(frozen=True)
class ThresholdCondition:
    """One term of a configurable fire-weather or other joint event."""

    field: str
    units: str
    threshold: float
    comparison: str = "ge"

    def __post_init__(self):
        checked = FieldProducts(self.field, self.units, (self.threshold,), self.comparison)
        object.__setattr__(self, "threshold", checked.thresholds[0])


_COMPOUND_SOURCE = r'''
extern "C" __global__ void ensemble_compound_field(
    const unsigned long long *pointers, const float *thresholds,
    const int *relations, float *result, unsigned long long points, int conditions) {
    unsigned long long point = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= points) return;
    bool event = true, valid = true;
    for (int condition = 0; condition < conditions; ++condition) {
        const float *source = reinterpret_cast<const float *>(pointers[condition]);
        float x = source[point], t = thresholds[condition];
        int relation = relations[condition];
        valid = valid && isfinite(x);
        bool term = relation == 0 ? x >= t : relation == 1 ? x > t :
                    relation == 2 ? x <= t : x < t;
        event = event && term;
    }
    result[point] = valid ? (event ? 1.0f : 0.0f) : __int_as_float(0x7fc00000);
}
'''


def compound_memory_plan(shape, conditions, *, reserved_bytes=0):
    """Joint-event diagnostic backing and the complete small argument table."""
    conditions = tuple(conditions)
    if not conditions or any(not isinstance(c, ThresholdCondition) for c in conditions):
        raise ValueError("a compound event needs ThresholdCondition terms")
    shape = tuple(_positive_int(n, "compound shape") for n in shape)
    if not shape:
        raise ValueError("a compound event needs a gridded input")
    count = len(conditions)
    return BatchMemoryPlan((BatchArraySpec("compound:event", shape, "member"),
                            BatchArraySpec("compound:pointers", (count,), "shared", "uint64"),
                            BatchArraySpec("compound:thresholds", (count,), "shared"),
                            BatchArraySpec("compound:relations", (count,), "shared", "int32")),
                           reserved_bytes=reserved_bytes)


class PreparedCompoundField:
    """A const-field joint event, followed by ordinary product reductions.

    The event is one when every condition holds, zero otherwise, and NaN
    when any term is missing. FieldProducts thresholds (0.5,) consequently
    provide its probability, paintball membership and spaghetti crossings.
    """

    def __init__(self, fields, conditions, *, available_bytes, reserved_bytes=0,
                 array_module=None):
        if array_module is None:
            import cupy as array_module
        self._xp = array_module
        self.conditions = tuple(conditions)
        names = {condition.field for condition in self.conditions}
        if set(fields) != names:
            raise ValueError("compound inputs must match all condition fields")
        self.fields = dict(fields)
        self.device = int(array_module.cuda.runtime.getDevice())
        shape = None
        for name, array in self.fields.items():
            if (not isinstance(array, array_module.ndarray) or array.dtype != np.dtype("float32")
                    or not array.flags.c_contiguous or array.ndim < 2
                    or int(array.device.id) != self.device):
                raise ValueError(f"{name} needs resident contiguous complete-roster float32 storage")
            if shape is not None and array.shape != shape:
                raise ValueError("compound conditions use different grids or member rosters")
            shape = array.shape
        if shape is None:
            raise ValueError("compound event has no input fields")
        self.members = _positive_int(shape[0], "members")
        self._shape = shape
        plan = compound_memory_plan(shape[1:], self.conditions, reserved_bytes=reserved_bytes)
        self.storage = BatchStorage(plan, self.members, array_module=array_module,
                                    available_bytes=available_bytes)
        _refuse_overlap(self.fields, self.storage.arrays)
        pointers = np.asarray([self.fields[c.field].data.ptr for c in self.conditions], np.uint64)
        thresholds = np.asarray([c.threshold for c in self.conditions], np.float32)
        relations = np.asarray([("ge", "gt", "le", "lt").index(c.comparison) for c in self.conditions], np.int32)
        for name, values in (("pointers", pointers), ("thresholds", thresholds), ("relations", relations)):
            self.storage.arrays[f"compound:{name}"].set(values)
        module = array_module.RawModule(code=_COMPOUND_SOURCE, options=("--std=c++17",))
        self._kernel = module.get_function("ensemble_compound_field")
        record_module("woof.ensemble.batch_products:compound", source=_COMPOUND_SOURCE,
                      options=("--std=c++17",), module=module)
        self._points = prod(shape)

    @property
    def output(self):
        return self.storage.arrays["compound:event"]

    def rebind_fields(self, fields):
        """Rebind const diagnostic pointers without changing event arithmetic."""
        fields = dict(fields)
        if set(fields) != {condition.field for condition in self.conditions}:
            raise ValueError("compound rebind must retain its complete condition table")
        for name, array in fields.items():
            if (not isinstance(array, self._xp.ndarray) or array.dtype != np.dtype("float32")
                    or not array.flags.c_contiguous or array.shape != self._shape
                    or int(array.device.id) != self.device):
                raise ValueError(f"{name} compound rebind needs the original resident float32 grid and roster")
        _refuse_overlap(fields, self.storage.arrays)
        pointers = np.asarray([fields[c.field].data.ptr for c in self.conditions], np.uint64)
        self.storage.arrays["compound:pointers"].set(pointers)
        self.fields = fields

    def __call__(self):
        if int(self._xp.cuda.runtime.getDevice()) != self.device:
            raise RuntimeError("compound event uses a different current device")
        arrays = self.storage.arrays
        self._kernel(((self._points + 255) // 256,), (256,),
                     (arrays["compound:pointers"], arrays["compound:thresholds"],
                      arrays["compound:relations"], self.output, np.uint64(self._points),
                      np.int32(len(self.conditions))))
        return self.output


@dataclass(frozen=True)
class FieldProducts:
    """One diagnostic field, with thresholds in its declared units."""

    field: str
    units: str
    thresholds: tuple[float, ...] = ()
    comparison: str = "ge"
    paintball: bool = False
    spaghetti: bool = False
    postage_stamp: bool = False
    # Experimental neighbourhood products, off unless named (see NEIGHBOURHOOD_CONTRACT).
    # nmep_km: NMEP radii; lpmm_km: the localized PMM's calculation radius; both in km
    # on a lattice of grid_spacing_m, which must be given with either.
    nmep_km: tuple[float, ...] = ()
    lpmm_km: float | None = None
    grid_spacing_m: float | None = None
    # Experimental percentile levels (percent, float32 words), off unless named (see PERCENTILE_LEVELS).
    percentiles: tuple[float, ...] = ()

    def __post_init__(self):
        if not isinstance(self.field, str) or not _IDENTIFIER.fullmatch(self.field):
            raise ValueError("product field needs a NetCDF identifier")
        if not isinstance(self.units, str) or not self.units.strip():
            raise ValueError(f"{self.field} needs explicit units")
        if self.comparison not in ("ge", "gt", "le", "lt"):
            raise ValueError(f"{self.field} comparison must be ge, gt, le or lt")
        thresholds = tuple(float(np.float32(x)) for x in self.thresholds)
        if any(not isfinite(x) for x in thresholds):
            raise ValueError(f"{self.field} thresholds must be finite float32")
        if len(set(thresholds)) != len(thresholds):
            raise ValueError(f"{self.field} has duplicate float32 thresholds")
        if (self.paintball or self.spaghetti) and not thresholds:
            raise ValueError(f"{self.field} contour products need thresholds")
        object.__setattr__(self, "thresholds", thresholds)
        if isinstance(self.percentiles, (str, bytes)) or any(
                isinstance(x, bool) or not isinstance(x, (int, float, np.floating, np.integer)) for x in self.percentiles):
            raise ValueError(f"{self.field} percentile levels must be numbers from 0 to 100")
        levels = tuple(float(np.float32(x)) + 0.0 for x in self.percentiles)
        if any(not isfinite(x) or x < 0.0 or x > 100.0 for x in levels):
            raise ValueError(f"{self.field} percentile levels must be finite float32 values from 0 to 100")
        if len(set(levels)) != len(levels):
            raise ValueError(f"{self.field} has duplicate float32 percentile levels")
        object.__setattr__(self, "percentiles", levels)
        radii = tuple(_positive_km(value, f"{self.field} NMEP radius") for value in self.nmep_km)
        if len(set(radii)) != len(radii):
            raise ValueError(f"{self.field} has duplicate NMEP radii")
        if radii and not thresholds:
            raise ValueError(f"{self.field} NMEP needs thresholds")
        object.__setattr__(self, "nmep_km", radii)
        if self.lpmm_km is not None:
            object.__setattr__(self, "lpmm_km", _positive_km(self.lpmm_km, f"{self.field} LPMM radius"))
        named = bool(radii) or self.lpmm_km is not None
        if self.grid_spacing_m is not None:
            if not named:
                raise ValueError(f"{self.field} grid_spacing_m names no neighbourhood product")
            spacing = self.grid_spacing_m
            if (isinstance(spacing, bool) or not isinstance(spacing, (int, float, np.floating, np.integer))
                    or not isfinite(float(spacing)) or float(spacing) <= 0):
                raise ValueError(f"{self.field} grid spacing must be a positive finite number of metres")
            object.__setattr__(self, "grid_spacing_m", float(spacing))
        elif named:
            raise ValueError(f"{self.field} NMEP/LPMM radii are in km and need the lattice grid spacing (grid_spacing_m)")

    def describe(self):
        row = {"field": self.field, "units": self.units,
               "thresholds": list(self.thresholds), "comparison": self.comparison,
               "paintball": self.paintball, "spaghetti": self.spaghetti,
               "postage": self.postage_stamp}
        # Plain requests keep their exact manifest identity.
        if self.nmep_km:
            row["nmep_km"] = list(self.nmep_km)
        if self.lpmm_km is not None:
            row["lpmm_km"] = self.lpmm_km
        if self.grid_spacing_m is not None:
            row["grid_spacing_m"] = self.grid_spacing_m
        if self.percentiles:
            row["percentiles"] = list(self.percentiles)
        return row

    @classmethod
    def from_description(cls, row):
        """Reconstruct a request from describe(), accepting both 'postage' and legacy 'postage_stamp'."""
        if not isinstance(row, dict):
            raise ValueError("product description must be a mapping")
        data = dict(row)
        if "postage" in data and "postage_stamp" in data and bool(data["postage"]) != bool(data["postage_stamp"]):
            raise ValueError("product description has conflicting postage and postage_stamp flags")
        if "postage" in data:
            data["postage_stamp"] = bool(data.pop("postage"))
        if "thresholds" in data:
            data["thresholds"] = tuple(data["thresholds"])
        if "nmep_km" in data:
            data["nmep_km"] = tuple(data["nmep_km"])
        if "percentiles" in data:
            data["percentiles"] = tuple(data["percentiles"])
        return cls(**data)


def _positive_km(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a positive finite number of km")
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number of km")
    return value


def product_memory_plan(requests, field_shapes, *, members, reserved_bytes=0, include_pmm=False, member_weights=None):
    """Price every output and threshold allocation, including membership maps.

    Inputs belong to the caller's forecast/diagnostic plan. This output plan
    must be added to that plan before admitting the forecast; it does not
    reserve unspecified asynchronous output queues or host staging buffers.
    """
    members = _positive_int(members, "members")
    requests = tuple(requests)
    if not requests or any(not isinstance(r, FieldProducts) for r in requests):
        raise ValueError("product plan needs FieldProducts requests")
    if len({r.field for r in requests}) != len(requests):
        raise ValueError("duplicate product fields would hide allocations")
    from woof.ensemble.member_weights import validate_weights, unequal_weights
    member_weights = validate_weights(member_weights, members)
    rows = ([BatchArraySpec("ensemble:weights", (members,), "shared", "float64")]
            if unequal_weights(member_weights) else [])
    for request in requests:
        try:
            shape = tuple(_positive_int(n, request.field) for n in field_shapes[request.field])
        except KeyError:
            raise ValueError(f"{request.field} has no diagnosed input shape") from None
        if not shape:
            raise ValueError(f"{request.field} needs a gridded field")
        for name in ("mean", "spread", "min", "max"):
            rows.append(BatchArraySpec(f"{request.field}:{name}", shape, "shared"))
        if include_pmm and request.field in ("refl", "rain_total"):
            rows.append(BatchArraySpec(f"{request.field}:pmm", shape, "shared"))
        rows.append(BatchArraySpec(f"{request.field}:finite_count", shape, "shared", "uint32"))
        thresholds = len(request.thresholds)
        if thresholds:
            rows.append(BatchArraySpec(f"{request.field}:thresholds", (thresholds,), "shared"))
            rows.append(BatchArraySpec(f"{request.field}:probability", (thresholds,) + shape, "shared"))
        if request.percentiles:
            levels = len(request.percentiles)
            rows.append(BatchArraySpec(f"{request.field}:percentiles", (levels,), "shared"))
            rows.append(BatchArraySpec(f"{request.field}:percentile", (levels,) + shape, "shared"))
        if request.paintball:
            rows.append(BatchArraySpec(f"{request.field}:paintball", (thresholds, (members + 63) // 64) + shape, "shared", "uint64"))
        if request.spaghetti:
            if len(shape) != 2 or min(shape) < 2:
                raise ValueError(f"{request.field} spaghetti needs a two-dimensional grid with at least two points per side")
            rows.append(BatchArraySpec(f"{request.field}:spaghetti", (thresholds, members, shape[0] - 1, shape[1] - 1), "shared", "uint8"))
        if request.postage_stamp:
            rows.append(BatchArraySpec(f"{request.field}:members", (members,) + shape, "shared"))
        if request.nmep_km or request.lpmm_km is not None:
            if len(shape) != 2:
                raise ValueError(f"{request.field} NMEP/LPMM need a two-dimensional grid")
            if request.nmep_km:
                rows.append(BatchArraySpec(f"{request.field}:nmep", (len(request.nmep_km), thresholds) + shape, "shared"))
            if request.lpmm_km is not None:
                rows.append(BatchArraySpec(f"{request.field}:lpmm", shape, "shared"))
                # Complete-roster float64 member means that rank the LPMM disc.
                rows.append(BatchArraySpec(f"{request.field}:lpmm_order", shape, "shared", "float64"))
    return BatchMemoryPlan(tuple(rows), reserved_bytes=reserved_bytes)


_SOURCE = r'''
extern "C" __device__ __forceinline__ bool selected(float x, float threshold, int relation) {
    return relation == 0 ? x >= threshold : relation == 1 ? x > threshold :
           relation == 2 ? x <= threshold : x < threshold;
}
extern "C" __global__ void ensemble_field_products(
    const float *values, const float *thresholds,
    float *mean, float *spread, float *minimum, float *maximum,
    unsigned int *finite_count, float *probability,
    unsigned long long *paintball,
    unsigned long long cells, int members, int threshold_count, int relation,
    int paintball_enabled, const double *weights, int weighted) {
    unsigned long long cell = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    unsigned int finite = 0;
    double total = 0.0, mass = 0.0, pair_mass = 0.0;
    float lo = values[cell], hi = lo;
    for (int member = 0; member < members; ++member) {
        float x = values[(unsigned long long)member * cells + cell];
        if (isfinite(x)) {
            ++finite;
            double w = weighted ? weights[member] : 1.0;
            total = __dadd_rn(total, weighted ? __dmul_rn(w, (double)x) : (double)x);
            pair_mass = __dadd_rn(pair_mass, __dmul_rn(mass, w));
            mass = __dadd_rn(mass, w);
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
    }
    finite_count[cell] = finite;
    double average = __ddiv_rn(total, weighted ? mass : (double)members);
    double deviations = 0.0;
    for (int member = 0; member < members; ++member) {
        double delta = __dsub_rn((double)values[(unsigned long long)member * cells + cell], average);
        double squared = __dmul_rn(delta, delta);
        deviations = __dadd_rn(deviations, weighted ? __dmul_rn(weights[member], squared) : squared);
    }
    float missing = __int_as_float(0x7fc00000);
    bool complete = finite == (unsigned int)members;
    mean[cell] = complete ? __double2float_rn(average) : missing;
    double spread_denominator = weighted ? __ddiv_rn(__dmul_rn(2.0, pair_mass), mass) : (double)(members - 1);
    spread[cell] = complete ? (members == 1 ? 0.0f :
        __double2float_rn(sqrt(__ddiv_rn(deviations, spread_denominator)))) : missing;
    minimum[cell] = complete ? lo : missing;
    maximum[cell] = complete ? hi : missing;
    int words = (members + 63) >> 6;
    for (int threshold = 0; threshold < threshold_count; ++threshold) {
        unsigned int count = 0;
        double event_mass = 0.0;
        for (int word = 0; word < words; ++word) {
            unsigned long long mask = 0;
            int end = min(members, (word + 1) * 64);
            for (int member = word * 64; member < end; ++member) {
                float x = values[(unsigned long long)member * cells + cell];
                if (isfinite(x) && selected(x, thresholds[threshold], relation)) {
                    ++count;
                    if (weighted) event_mass = __dadd_rn(event_mass, weights[member]);
                    mask |= 1ULL << (member - word * 64);
                }
            }
            if (paintball_enabled)
                paintball[((unsigned long long)threshold * words + word) * cells + cell] = mask;
        }
        probability[(unsigned long long)threshold * cells + cell] = complete ?
            __double2float_rn(__ddiv_rn(weighted ? event_mass : (double)count, weighted ? mass : (double)members)) : missing;
    }
}
extern "C" __global__ void ensemble_spaghetti_cells(
    const float *values, const float *thresholds, unsigned char *crossings,
    int nx, int ny, int members, int threshold_count, int relation) {
    unsigned long long cell = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long cells = (unsigned long long)(nx - 1) * (ny - 1);
    if (cell >= cells) return;
    int x = cell % (nx - 1), y = cell / (nx - 1);
    unsigned long long pixels = (unsigned long long)nx * ny;
    for (int threshold = 0; threshold < threshold_count; ++threshold) {
        for (int member = 0; member < members; ++member) {
            unsigned long long top = (unsigned long long)member * pixels + (unsigned long long)y * nx + x;
            float a = values[top], b = values[top + 1], c = values[top + nx + 1], d = values[top + nx];
            unsigned char code = 255;
            if (isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d)) {
                float t = thresholds[threshold];
                code = (selected(a, t, relation) ? 1 : 0) |
                       (selected(b, t, relation) ? 2 : 0) |
                       (selected(c, t, relation) ? 4 : 0) |
                       (selected(d, t, relation) ? 8 : 0);
            }
            crossings[((unsigned long long)threshold * members + member) * cells + cell] = code;
        }
    }
}
'''


#: Ensemble percentiles (experimental, opt-in; PERCENTILE_LEVELS). One thread per cell, no per-thread buffer, so any
#: roster size fits: a member's place in the order is counted (members below it, ties by member index: a stable sort).
#: Equal weights: numpy's default percentile ("linear", Hyndman and Fan type 7), h = (n - 1) p / 100, k = floor(h),
#: x(k) + (h - k) (x(k+1) - x(k)). Unequal weights w (zero weights take no part): x(i) sits at
#:     c(i) = (S(i) - w(i)/2 - w(0)/2) / (W - w(0)/2 - w(n-1)/2),
#: S(i) the weight of x(0) .. x(i) summed in member order and W the total, and the percentile interpolates x linearly
#: over c at p / 100; with equal weights c(i) = i / (n - 1), type 7 again. The interpolation is numpy's _lerp (from the
#: nearer end). Every double operation is an explicit _rn intrinsic, so no contraction differs from the Rust reducer
#: (rw-wrfbatch ensemble_reduce.rs cell_percentiles), which follows this arithmetic word for word. A cell where any
#: member is not finite is NaN, as the mean, minimum and maximum are.
_PERCENTILE_SOURCE = r'''
__device__ __forceinline__ double pct_lerp(double a, double b, double t) {
    double d = __dsub_rn(b, a);
    return t >= 0.5 ? __dsub_rn(b, __dmul_rn(d, __dsub_rn(1.0, t))) : __dadd_rn(a, __dmul_rn(d, t));
}
__device__ __forceinline__ bool pct_before(float other, int j, float x, int m) {
    return other < x || (other == x && j < m);
}
extern "C" __global__ void ensemble_field_percentiles(
    const float *values, const float *levels, float *percentile,
    unsigned long long cells, int members, int level_count,
    const double *weights, int weighted) {
    unsigned long long cell = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    float missing = __int_as_float(0x7fc00000);
    bool complete = true;
    for (int m = 0; m < members; ++m)
        if (!isfinite(values[(unsigned long long)m * cells + cell])) complete = false;
    if (!complete) {
        for (int l = 0; l < level_count; ++l) percentile[(unsigned long long)l * cells + cell] = missing;
        return;
    }
    if (!weighted) {
        for (int l = 0; l < level_count; ++l) {
            double h = __dmul_rn((double)(members - 1), __ddiv_rn((double)levels[l], 100.0));
            int lo = (int)floor(h);
            if (lo > members - 1) lo = members - 1;
            int hi = lo + 1 < members ? lo + 1 : members - 1;
            float a = 0.0f, b = 0.0f;
            for (int m = 0; m < members; ++m) {
                float x = values[(unsigned long long)m * cells + cell];
                int rank = 0;
                for (int j = 0; j < members; ++j)
                    rank += pct_before(values[(unsigned long long)j * cells + cell], j, x, m);
                if (rank == lo) a = x;
                if (rank == hi) b = x;
            }
            percentile[(unsigned long long)l * cells + cell] =
                __double2float_rn(pct_lerp((double)a, (double)b, __dsub_rn(h, (double)lo)));
        }
        return;
    }
    // Weighted: rank among the members of positive weight, the total, and the end members' weights.
    int n = 0;
    double total = 0.0;
    for (int m = 0; m < members; ++m)
        if (weights[m] > 0.0) { ++n; total = __dadd_rn(total, weights[m]); }
    double first = 0.0, last = 0.0;
    float only = 0.0f;
    for (int m = 0; m < members; ++m) {
        if (!(weights[m] > 0.0)) continue;
        float x = values[(unsigned long long)m * cells + cell];
        int rank = 0;
        for (int j = 0; j < members; ++j)
            if (weights[j] > 0.0) rank += pct_before(values[(unsigned long long)j * cells + cell], j, x, m);
        if (rank == 0) { first = weights[m]; only = x; }
        if (rank == n - 1) last = weights[m];
    }
    if (n == 1) {
        for (int l = 0; l < level_count; ++l)
            percentile[(unsigned long long)l * cells + cell] = __double2float_rn((double)only);
        return;
    }
    double denominator = __dsub_rn(__dsub_rn(total, __dmul_rn(0.5, first)), __dmul_rn(0.5, last));
    for (int l = 0; l < level_count; ++l) {
        double q = __ddiv_rn((double)levels[l], 100.0);
        // a: the highest rank whose position is at or below q (rank 0 sits at 0); then the member one rank above it.
        int best = -1;
        float xa = 0.0f;
        double ca = 0.0;
        for (int m = 0; m < members; ++m) {
            if (!(weights[m] > 0.0)) continue;
            float x = values[(unsigned long long)m * cells + cell];
            int rank = 0;
            double through = 0.0;
            for (int j = 0; j < members; ++j) {
                if (!(weights[j] > 0.0)) continue;
                float other = values[(unsigned long long)j * cells + cell];
                rank += pct_before(other, j, x, m);
                if (other < x || (other == x && j <= m)) through = __dadd_rn(through, weights[j]);
            }
            double c = __ddiv_rn(__dsub_rn(__dsub_rn(through, __dmul_rn(0.5, weights[m])), __dmul_rn(0.5, first)), denominator);
            if (c <= q && rank > best) { best = rank; xa = x; ca = c; }
        }
        double result = (double)xa;
        if (best + 1 < n) {
            float xb = 0.0f;
            double cb = 0.0;
            for (int m = 0; m < members; ++m) {
                if (!(weights[m] > 0.0)) continue;
                float x = values[(unsigned long long)m * cells + cell];
                int rank = 0;
                double through = 0.0;
                for (int j = 0; j < members; ++j) {
                    if (!(weights[j] > 0.0)) continue;
                    float other = values[(unsigned long long)j * cells + cell];
                    rank += pct_before(other, j, x, m);
                    if (other < x || (other == x && j <= m)) through = __dadd_rn(through, weights[j]);
                }
                if (rank == best + 1) {
                    xb = x;
                    cb = __ddiv_rn(__dsub_rn(__dsub_rn(through, __dmul_rn(0.5, weights[m])), __dmul_rn(0.5, first)), denominator);
                }
            }
            double span = __dsub_rn(cb, ca);
            double t = span > 0.0 ? fmin(__ddiv_rn(__dsub_rn(q, ca), span), 1.0) : 0.0;
            result = pct_lerp((double)xa, (double)xb, t);
        }
        percentile[(unsigned long long)l * cells + cell] = __double2float_rn(result);
    }
}
'''

_PERCENTILE_MODULES = {}


def _percentile_kernel(xp):
    device = int(xp.cuda.runtime.getDevice())
    kernel = _PERCENTILE_MODULES.get(device)
    if kernel is None:
        module = xp.RawModule(code=_PERCENTILE_SOURCE, options=("--std=c++17",))
        record_module("woof.ensemble.batch_products:percentiles", source=_PERCENTILE_SOURCE,
                      options=("--std=c++17",), module=module)
        kernel = _PERCENTILE_MODULES[device] = module.get_function("ensemble_field_percentiles")
    return kernel


def _launch_percentiles(xp, values, levels, output, members, weights=None):
    """One percentile launch over a resident (member, grid...) float32 field; ``weights`` a device float64 roster
    (any positive scale) or None for equal weights."""
    cells = int(prod(values.shape[1:]))
    _percentile_kernel(xp)(((cells + 255) // 256,), (256,),
                           (values, levels, output, np.uint64(cells), np.int32(members), np.int32(levels.shape[0]),
                            weights if weights is not None else levels, np.int32(weights is not None)))


def _device_interval(array):
    return int(array.data.ptr), int(array.data.ptr) + int(array.nbytes)


def _refuse_overlap(inputs, outputs):
    intervals = [(name, *_device_interval(array)) for name, array in outputs.items()]
    for name, start, end in intervals:
        for source, array in inputs.items():
            left, right = _device_interval(array)
            if start < right and left < end:
                raise ValueError(f"product output {name} overlaps forecast input {source}; reduction would mutate a member")
    for pos, (name, start, end) in enumerate(intervals):
        for other, left, right in intervals[pos + 1:]:
            if start < right and left < end:
                raise ValueError(f"product outputs {name} and {other} overlap")


def probability_matched_mean(values, mean, xp, member_weights=None):
    """GPU rank matching, optionally drawing from a weighted member CDF.

    Each finite grid cell carries its member's probability mass. Equal mean
    ranks share their draws. Uniform weights retain the existing PMM exactly.
    """
    flat = mean.reshape(-1)
    indices = xp.flatnonzero(xp.isfinite(flat))
    source = values.reshape(-1)
    finite = xp.isfinite(source)
    source_order = xp.argsort(-source[finite], kind="stable")
    pool = source[finite][source_order]
    out = xp.full(flat.shape, xp.nan, dtype=xp.float32)
    if indices.size and pool.size:
        order = xp.argsort(-flat[indices], kind="stable")
        ranks = flat[indices[order]]
        quantiles = xp.arange(indices.size, dtype=xp.float64) / indices.size
        if member_weights is None:
            picks = (xp.arange(indices.size, dtype=xp.float64) * (pool.size / indices.size)).astype(xp.int64)
        else:
            weights = xp.asarray(member_weights, dtype=xp.float64)
            mass = xp.broadcast_to(weights.reshape((-1,) + (1,) * (values.ndim - 1)), values.shape)
            mass = mass.reshape(-1)[finite][source_order]
            cumulative = xp.cumsum(mass)
            picks = xp.minimum(xp.searchsorted(cumulative, quantiles * cumulative[-1], side="right"), pool.size - 1)
        draws = pool[picks]
        group = xp.cumsum(xp.concatenate((xp.asarray([True]), ranks[1:] != ranks[:-1]))) - 1
        draws = (xp.bincount(group, weights=draws) / xp.bincount(group))[group]
        out[indices[order]] = draws
    return out.reshape(mean.shape)


# ---------------------------------------------------------------------------
# Neighbourhood products: NMEP and localized PMM (experimental, opt-in per request)
# ---------------------------------------------------------------------------
#
# NMEP, the neighbourhood maximum ensemble probability (Schwartz and Sobash 2017,
# Mon. Wea. Rev. 145, 3397-3418, after Roberts and Lean 2008): each member is
# reduced to "the event happens somewhere in the disc of radius r around this
# point", then the member fraction is taken. Taking the fraction first and the
# neighbourhood maximum after would report one member's hit at full confidence.
# The disc is every grid offset with dy*dy + dx*dx <= r*r (r in grid lengths),
# clipped to the grid: no edge value is replicated outward. Unsmoothed.
#
# LPMM, the localized probability-matched mean (Clark 2017, Wea. Forecasting 32,
# 1569-1583; the point-wise form of Snook et al. 2019, Wea. Forecasting 34): at
# each point, Ebert's (2001) PMM restricted to the disc of the calculation radius
# around that point, read at that point. In the disc's n complete-roster points the
# point's ensemble-mean rank i (ties by flat index, Ebert's exact rule) picks the
# (i*M)-th largest of the n*M pooled member values. Every output is therefore a
# member value from its own neighbourhood, and local intensity is kept where a
# domain-wide PMM would hand one region's extremes to another.
#
# Both follow the aggregate rule above: a point where any member is not finite
# is NaN; a non-finite neighbour is skipped (it never turns a hit into a miss).
NEIGHBOURHOOD_CONTRACT = "gpuwm-ensemble-neighbourhood-products.v1"
# Thresholds one NMEP launch counts at once (the kernel accumulator); more are launched in blocks.
_NMEP_THRESHOLD_BLOCK = 16

# The product table: which fields carry which neighbourhood rows when a caller
# asks for them (with_neighbourhood_products). Radii are km on the product lattice.
DEFAULT_NEIGHBOURHOODS = {
    "refl": {"nmep_km": (40.0,), "lpmm_km": 60.0},
    "qpf_1h": {"nmep_km": (40.0,), "lpmm_km": 60.0},
    "qpf_3h": {"nmep_km": (40.0,), "lpmm_km": 60.0},
    "qpf_6h": {"nmep_km": (40.0,), "lpmm_km": 60.0},
    "rain_total": {"nmep_km": (40.0,), "lpmm_km": 60.0},
    "uh": {"nmep_km": (40.0,), "lpmm_km": 60.0},
    "uh01": {"nmep_km": (40.0,)},
    "uh02": {"nmep_km": (40.0,)},
    "uh03": {"nmep_km": (40.0,)},
}


def with_neighbourhood_products(requests, *, grid_spacing_m, table=None):
    """Attach the table's NMEP radii and LPMM radius to the fields it names.

    Requests for other fields are returned as the same objects, so their
    manifest identity and allocations do not change.
    """
    if (isinstance(grid_spacing_m, bool) or not isinstance(grid_spacing_m, (int, float, np.floating, np.integer))
            or not isfinite(float(grid_spacing_m)) or float(grid_spacing_m) <= 0):
        raise ValueError("neighbourhood products need the lattice grid spacing in metres (positive, finite)")
    from dataclasses import replace
    table = DEFAULT_NEIGHBOURHOODS if table is None else table
    attached = []
    for request in requests:
        row = table.get(request.field)
        nmep = tuple(row.get("nmep_km", ())) if row and request.thresholds else ()
        lpmm = row.get("lpmm_km") if row else None
        if not nmep and lpmm is None:
            attached.append(request)
            continue
        attached.append(replace(request, nmep_km=nmep, lpmm_km=lpmm, grid_spacing_m=float(grid_spacing_m)))
    return tuple(attached)


def without_neighbourhood(request):
    """The same request with no neighbourhood rows (the tile and CPU-reduction form)."""
    if not request.nmep_km and request.lpmm_km is None:
        return request
    from dataclasses import replace
    return replace(request, nmep_km=(), lpmm_km=None, grid_spacing_m=None)


def neighbourhood_cells(request):
    """(NMEP radii, LPMM radius) in grid lengths of the request's lattice."""
    spacing = request.grid_spacing_m
    nmep = tuple(km * 1000.0 / spacing for km in request.nmep_km)
    lpmm = None if request.lpmm_km is None else request.lpmm_km * 1000.0 / spacing
    return nmep, lpmm


def neighbourhood_receipt(request):
    nmep, lpmm = neighbourhood_cells(request)
    return {"contract": NEIGHBOURHOOD_CONTRACT, "grid_spacing_m": request.grid_spacing_m,
            "nmep_km": list(request.nmep_km), "nmep_radius_cells": list(nmep),
            "lpmm_km": request.lpmm_km, "lpmm_radius_cells": lpmm,
            "neighbourhood": "disc dy*dy+dx*dx <= r*r, clipped to the grid",
            "nmep": "member event anywhere in the disc, then the member fraction",
            "lpmm_ties": "equal ensemble means rank by flat index (Ebert)",
            "smoothing": "none"}


_NEIGHBOURHOOD_SOURCE = r'''
extern "C" __device__ __forceinline__ bool nb_selected(float x, float threshold, int relation) {
    return relation == 0 ? x >= threshold : relation == 1 ? x > threshold :
           relation == 2 ? x <= threshold : x < threshold;
}
extern "C" __global__ void ensemble_nmep(
    const float *values, const float *thresholds, const double *radius_sq, const int *reach,
    float *nmep, int ny, int nx, int members, int threshold_count, int radius_count,
    int relation, const double *weights, int weighted) {
    long long cells = (long long)ny * nx;
    long long cell = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    int y = (int)(cell / nx), x = (int)(cell % nx);
    bool complete = true;
    double mass = 0.0;
    for (int m = 0; m < members; ++m) {
        if (!isfinite(values[(long long)m * cells + cell])) complete = false;
        mass = __dadd_rn(mass, weighted ? weights[m] : 1.0);
    }
    float missing = __int_as_float(0x7fc00000);
    // ge/gt are reached by the disc maximum, le/lt by the disc minimum.
    bool upper = relation <= 1;
    for (int r = 0; r < radius_count; ++r) {
        float *plane = nmep + (long long)r * threshold_count * cells;
        if (!complete) {
            for (int t = 0; t < threshold_count; ++t) plane[(long long)t * cells + cell] = missing;
            continue;
        }
        double hits[16];
        for (int t = 0; t < threshold_count; ++t) hits[t] = 0.0;
        int lim = reach[r];
        double rsq = radius_sq[r];
        for (int m = 0; m < members; ++m) {
            const float *member = values + (long long)m * cells;
            float extreme = 0.0f;
            bool found = false;
            for (int dy = -lim; dy <= lim; ++dy) {
                int yy = y + dy;
                if (yy < 0 || yy >= ny) continue;
                for (int dx = -lim; dx <= lim; ++dx) {
                    if ((double)(dy * dy + dx * dx) > rsq) continue;
                    int xx = x + dx;
                    if (xx < 0 || xx >= nx) continue;
                    float v = member[(long long)yy * nx + xx];
                    if (!isfinite(v)) continue;
                    if (!found) { extreme = v; found = true; }
                    else extreme = upper ? fmaxf(extreme, v) : fminf(extreme, v);
                }
            }
            if (!found) continue;
            double w = weighted ? weights[m] : 1.0;
            for (int t = 0; t < threshold_count; ++t)
                if (nb_selected(extreme, thresholds[t], relation)) hits[t] = __dadd_rn(hits[t], w);
        }
        for (int t = 0; t < threshold_count; ++t)
            plane[(long long)t * cells + cell] = __double2float_rn(
                __ddiv_rn(hits[t], weighted ? mass : (double)members));
    }
}
extern "C" __global__ void ensemble_lpmm_order(
    const float *values, double *order, long long cells, int members) {
    long long cell = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    double total = 0.0;
    for (int m = 0; m < members; ++m) {
        float v = values[(long long)m * cells + cell];
        if (!isfinite(v)) { order[cell] = __longlong_as_double(0x7ff8000000000000LL); return; }
        total = __dadd_rn(total, (double)v);
    }
    order[cell] = __ddiv_rn(total, (double)members);
}
__device__ __forceinline__ unsigned int nb_key(float v) {
    unsigned int u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float nb_value(unsigned int key) {
    return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}
__device__ unsigned long long nb_block_sum(unsigned long long value, unsigned long long *scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    unsigned long long total = scratch[0];
    __syncthreads();
    return total;
}
extern "C" __global__ void ensemble_lpmm(
    const float *values, const double *order, float *lpmm,
    int ny, int nx, int members, int reach, double radius_sq) {
    __shared__ unsigned long long scratch[256];
    long long cells = (long long)ny * nx;
    long long cell = blockIdx.x;
    if (cell >= cells) return;
    double centre = order[cell];
    if (isnan(centre)) {
        if (threadIdx.x == 0) lpmm[cell] = __int_as_float(0x7fc00000);
        return;
    }
    int y = (int)(cell / nx), x = (int)(cell % nx);
    // The disc's bounding box, clipped to the grid.
    int y0 = max(0, y - reach), y1 = min(ny - 1, y + reach);
    int x0 = max(0, x - reach), x1 = min(nx - 1, x + reach);
    int width = x1 - x0 + 1;
    long long area = (long long)(y1 - y0 + 1) * width;
    unsigned long long above = 0;
    for (long long k = threadIdx.x; k < area; k += blockDim.x) {
        int yy = y0 + (int)(k / width), xx = x0 + (int)(k % width);
        int dy = yy - y, dx = xx - x;
        if ((double)(dy * dy + dx * dx) > radius_sq) continue;
        long long p = (long long)yy * nx + xx;
        double mean = order[p];
        if (isnan(mean)) continue;
        if (mean > centre || (mean == centre && p < cell)) ++above;
    }
    // The point's rank i picks pooled value i*M (0-based, descending); the
    // k-th largest key is the largest t with count(key >= t) >= k + 1.
    unsigned long long target = nb_block_sum(above, scratch) * (unsigned long long)members + 1ULL;
    unsigned int t = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        unsigned int candidate = t | (1u << bit);
        unsigned long long count = 0;
        for (long long k = threadIdx.x; k < area; k += blockDim.x) {
            int yy = y0 + (int)(k / width), xx = x0 + (int)(k % width);
            int dy = yy - y, dx = xx - x;
            if ((double)(dy * dy + dx * dx) > radius_sq) continue;
            long long p = (long long)yy * nx + xx;
            if (isnan(order[p])) continue;
            for (int m = 0; m < members; ++m)
                count += nb_key(values[(long long)m * cells + p]) >= candidate;
        }
        if (nb_block_sum(count, scratch) >= target) t = candidate;
    }
    if (threadIdx.x == 0) lpmm[cell] = nb_value(t);
}
'''

_NEIGHBOURHOOD_MODULES = {}


def _neighbourhood_kernels(xp):
    device = int(xp.cuda.runtime.getDevice())
    kernels = _NEIGHBOURHOOD_MODULES.get(device)
    if kernels is None:
        module = xp.RawModule(code=_NEIGHBOURHOOD_SOURCE, options=("--std=c++17",))
        record_module("woof.ensemble.batch_products:neighbourhood", source=_NEIGHBOURHOOD_SOURCE,
                      options=("--std=c++17",), module=module)
        kernels = tuple(module.get_function(name) for name in ("ensemble_nmep", "ensemble_lpmm_order", "ensemble_lpmm"))
        _NEIGHBOURHOOD_MODULES[device] = kernels
    return kernels


def reduce_neighbourhood(values, request, xp, *, member_weights=None, outputs=None):
    """NMEP and LPMM of one resident (member, y, x) float32 field, on its GPU.

    Returns {"<field>:nmep": (radii, thresholds, y, x), "<field>:lpmm": (y, x)}
    for what the request names, writing into ``outputs`` when it holds them.
    """
    field = request.field
    if not request.nmep_km and request.lpmm_km is None:
        raise ValueError(f"{field} names no neighbourhood product")
    if xp is np or not hasattr(xp, "RawModule") or not isinstance(values, xp.ndarray):
        raise RuntimeError(f"{field} NMEP/LPMM run on the GPU; this call has no CUDA arrays")
    if (values.dtype != np.dtype("float32") or not values.flags.c_contiguous or values.ndim != 3
            or int(values.device.id) != int(xp.cuda.runtime.getDevice())):
        raise ValueError(f"{field} NMEP/LPMM need resident contiguous float32 (member, y, x) on the current device")
    members, ny, nx = (int(n) for n in values.shape)
    from woof.ensemble.member_weights import validate_weights, unequal_weights
    weights = validate_weights(member_weights, members)
    weighted = unequal_weights(weights)
    nmep_cells, lpmm_cells = neighbourhood_cells(request)
    nmep_kernel, order_kernel, lpmm_kernel = _neighbourhood_kernels(xp)
    outputs = {} if outputs is None else outputs
    result = {}
    cells = ny * nx
    if request.nmep_km:
        shape = (len(nmep_cells), len(request.thresholds), ny, nx)
        plane = outputs.get(f"{field}:nmep")
        if plane is None:
            plane = xp.empty(shape, dtype=xp.float32)
        elif tuple(plane.shape) != shape or plane.dtype != np.dtype("float32"):
            raise ValueError(f"{field}:nmep output does not match the request's radii and thresholds")
        radius_sq = xp.asarray([r * r for r in nmep_cells], dtype=xp.float64)
        reach = xp.asarray([int(np.floor(r)) for r in nmep_cells], dtype=xp.int32)
        mass = (xp.asarray(np.asarray(weights, np.float64) / max(weights), dtype=xp.float64)
                if weighted else radius_sq)
        relation = ("ge", "gt", "le", "lt").index(request.comparison)
        count = len(request.thresholds)
        for start in range(0, count, _NMEP_THRESHOLD_BLOCK):
            block = request.thresholds[start:start + _NMEP_THRESHOLD_BLOCK]
            target = plane if len(block) == count else xp.empty((len(nmep_cells), len(block), ny, nx), dtype=xp.float32)
            nmep_kernel(((cells + 255) // 256,), (256,),
                        (values, xp.asarray(block, dtype=xp.float32), radius_sq, reach, target, np.int32(ny),
                         np.int32(nx), np.int32(members), np.int32(len(block)), np.int32(len(nmep_cells)),
                         np.int32(relation), mass, np.int32(weighted)))
            if target is not plane:
                plane[:, start:start + len(block)] = target
        result[f"{field}:nmep"] = plane
    if request.lpmm_km is not None:
        if weighted:
            raise ValueError(f"{field} LPMM with unequal member weights is not built; "
                             "drop lpmm_km or use equal weights")
        plane = outputs.get(f"{field}:lpmm")
        if plane is None:
            plane = xp.empty((ny, nx), dtype=xp.float32)
        elif tuple(plane.shape) != (ny, nx) or plane.dtype != np.dtype("float32"):
            raise ValueError(f"{field}:lpmm output does not match the grid")
        order = outputs.get(f"{field}:lpmm_order")
        if order is None:
            order = xp.empty((ny, nx), dtype=xp.float64)
        order_kernel(((cells + 255) // 256,), (256,), (values, order, np.int64(cells), np.int32(members)))
        lpmm_kernel((cells,), (256,), (values, order, plane, np.int32(ny), np.int32(nx), np.int32(members),
                                       np.int32(int(np.floor(lpmm_cells))), np.float64(lpmm_cells * lpmm_cells)))
        result[f"{field}:lpmm"] = plane
    return result


def apply_member_weights(products, member_weights):
    """Weight the existing aggregate buffers on their resident GPU.

    Missing members still mask a cell. Weights never change that denominator.
    The sample spread uses the reliability-weight correction 1-sum(w**2).
    """
    xp = products._xp
    weights = np.asarray(member_weights, dtype=np.float64)
    if (weights.shape != (products.members,) or not np.isfinite(weights).all()
            or (weights < 0).any() or not (weights > 0).any() or not np.isfinite(weights.sum())):
        raise ValueError("member weights must be finite nonnegative masses with a positive finite total for the complete roster")
    weights = weights / weights.sum()
    device_weights = xp.asarray(weights)
    for request in products.requests:
        values = products.fields[request.field]
        w = device_weights.reshape((-1,) + (1,) * (values.ndim - 1))
        complete = xp.all(xp.isfinite(values), axis=0)
        mean = xp.sum(w * values, axis=0)
        prefix = request.field + ":"
        products.outputs[prefix + "mean"][:] = xp.where(complete, mean, xp.nan)
        correction = float(1 - np.sum(weights ** 2))
        variance = xp.sum(w * (values - mean) ** 2, axis=0)
        spread = xp.sqrt(variance / correction) if correction > 0 else xp.zeros_like(mean)
        products.outputs[prefix + "spread"][:] = xp.where(complete, spread, xp.nan)
        compare = {"ge": xp.greater_equal, "gt": xp.greater, "le": xp.less_equal, "lt": xp.less}[request.comparison]
        for position, threshold in enumerate(request.thresholds):
            products.outputs[prefix + "probability"][position] = xp.where(
                complete, xp.sum(w * compare(values, threshold), axis=0), xp.nan)
        if prefix + "pmm" in products.outputs:
            products.outputs[prefix + "pmm"][:] = probability_matched_mean(
                values, products.outputs[prefix + "mean"], xp,
                None if np.all(weights == weights[0]) else weights)
        if prefix + "percentile" in products.outputs and not np.all(weights == weights[0]):
            if xp is np or not hasattr(xp, "RawModule"):
                raise RuntimeError(f"{request.field} weighted percentiles run on the GPU; these products have no CUDA arrays")
            # The kernel's weights at the reducer's scale (each over the largest), so the CUDA and Rust words agree.
            _launch_percentiles(xp, values, products.outputs[prefix + "percentiles"], products.outputs[prefix + "percentile"],
                                products.members, xp.asarray(weights / weights.max(), dtype=xp.float64))
        if prefix + "nmep" in products.outputs and not np.all(weights == weights[0]) and xp is not np and hasattr(xp, "RawModule"):
            from dataclasses import replace
            reduce_neighbourhood(values, replace(request, lpmm_km=None), xp,
                                 member_weights=weights.tolist(), outputs=products.outputs)
    return products


class PreparedProductFrame:
    """Bound product launchers; calls allocate no forecast-sized device arrays."""

    def __init__(self, *, fields, requests, storage, array_module, member_weights=None):
        self.fields, self.requests, self.storage = dict(fields), tuple(requests), storage
        self.members = storage.members
        self.member_weights = member_weights
        self.calls = 0
        self.device = int(array_module.cuda.runtime.getDevice())
        self._xp = array_module
        _refuse_overlap(self.fields, storage.arrays)
        module = array_module.RawModule(code=_SOURCE, options=("--std=c++17",))
        self._reduce = module.get_function("ensemble_field_products")
        self._spaghetti = module.get_function("ensemble_spaghetti_cells")
        record_module("woof.ensemble.batch_products:field-products", source=_SOURCE,
                      options=("--std=c++17",), module=module)
        self._launches = []
        for request in self.requests:
            field = request.field
            outputs = storage.arrays
            shape = self.fields[field].shape[1:]
            count = prod(shape)
            get = lambda name: outputs[f"{field}:{name}"]
            # Unused pointers point at existing typed outputs. The kernel only
            # dereferences them when the corresponding output was requested.
            thresholds = get("thresholds") if request.thresholds else get("mean")
            probability = get("probability") if request.thresholds else get("mean")
            paintball = get("paintball") if request.paintball else get("finite_count")
            relation = ("ge", "gt", "le", "lt").index(request.comparison)
            args = (self.fields[field], thresholds, get("mean"), get("spread"),
                    get("min"), get("max"), get("finite_count"), probability,
                    paintball, np.uint64(count), np.int32(self.members),
                    np.int32(len(request.thresholds)), np.int32(relation),
                    np.int32(request.paintball), outputs.get("ensemble:weights", get("mean")),
                    np.int32("ensemble:weights" in outputs))
            self._launches.append((self._reduce, ((count + 255) // 256,), args))
            if request.spaghetti:
                ny, nx = shape
                cells = (nx - 1) * (ny - 1)
                args = (self.fields[field], thresholds, get("spaghetti"), np.int32(nx),
                        np.int32(ny), np.int32(self.members), np.int32(len(request.thresholds)),
                        np.int32(relation))
                self._launches.append((self._spaghetti, ((cells + 255) // 256,), args))
            if request.percentiles:
                args = (self.fields[field], get("percentiles"), get("percentile"), np.uint64(count),
                        np.int32(self.members), np.int32(len(request.percentiles)),
                        outputs.get("ensemble:weights", get("percentiles")), np.int32("ensemble:weights" in outputs))
                self._launches.append((_percentile_kernel(array_module), ((count + 255) // 256,), args))

    @property
    def outputs(self):
        return self.storage.arrays

    def __call__(self):
        if int(self._xp.cuda.runtime.getDevice()) != self.device:
            raise RuntimeError("product launch uses a different current device than its resident member arrays")
        for kernel, grid, args in self._launches:
            kernel(grid, (256,), args)
        for request in self.requests:
            if request.postage_stamp:
                self._xp.copyto(self.outputs[f"{request.field}:members"], self.fields[request.field])
            if f"{request.field}:pmm" in self.outputs:
                self.outputs[f"{request.field}:pmm"][:] = probability_matched_mean(
                    self.fields[request.field], self.outputs[f"{request.field}:mean"], self._xp, self.member_weights)
            if request.nmep_km or request.lpmm_km is not None:
                reduce_neighbourhood(self.fields[request.field], request, self._xp,
                                     member_weights=self.member_weights, outputs=self.outputs)
        self.calls += 1
        return self.outputs

    def receipt(self):
        from woof.ensemble.member_weights import weight_receipt
        neighbourhood = {r.field: neighbourhood_receipt(r) for r in self.requests
                         if r.nmep_km or r.lpmm_km is not None}
        return {**weight_receipt(range(self.members), self.member_weights),
                **({"neighbourhood": neighbourhood} if neighbourhood else {}),
                "contract": PRODUCT_CONTRACT, "members": self.members,
                "device": self.device, "spread_ddof": 1,
                "nonfinite_policy": "mask aggregate; retain finite_count",
                "probability_scale": "fraction", "input_layout": "member-outermost",
                "requests": [r.describe() for r in self.requests],
                "allocations": list(self.storage.plan.inventory(self.members)),
                "required_bytes": self.storage.plan.required_bytes(self.members),
                "reserved_bytes": self.storage.plan.reserved_bytes,
                "launches_per_frame": len(self._launches)}


def prepare_product_frame(fields, requests, *, available_bytes, reserved_bytes=0,
                          array_module=None, member_weights=None):
    """Bind const resident member fields and allocate the declared products.

    Supplying a budget prevents output buffers from exhausting memory after
    forecast admission. A caller uses product_memory_plan to include this
    exact ledger in the whole-forecast admission check before allocation.
    """
    if array_module is None:
        import cupy as array_module
    fields, requests = dict(fields), tuple(requests)
    if not requests:
        raise ValueError("no product fields were requested")
    requested = {r.field for r in requests}
    if set(fields) != requested:
        raise ValueError("resident product inputs must match the requested fields exactly")
    device = int(array_module.cuda.runtime.getDevice())
    members = None
    shapes = {}
    for name, array in fields.items():
        if not isinstance(array, array_module.ndarray):
            raise TypeError(f"{name} must be a resident device array")
        if array.dtype != np.dtype("float32") or not array.flags.c_contiguous or array.ndim < 2:
            raise ValueError(f"{name} needs contiguous float32 (member, grid...) storage")
        if int(array.device.id) != device:
            raise ValueError(f"{name} resides on a different device than the product launch")
        count = _positive_int(array.shape[0], "members")
        if members is not None and count != members:
            raise ValueError("product fields have different member rosters")
        members, shapes[name] = count, array.shape[1:]
    if members > np.iinfo(np.int32).max:
        raise ValueError("member count exceeds the CUDA int32 product ABI")
    from woof.ensemble.member_weights import validate_weights
    member_weights = validate_weights(member_weights, members)
    plan = product_memory_plan(requests, shapes, members=members, reserved_bytes=reserved_bytes,
                               include_pmm=True, member_weights=member_weights)
    storage = BatchStorage(plan, members, array_module=array_module, available_bytes=available_bytes)
    if "ensemble:weights" in storage.arrays:
        scale = max(member_weights)
        storage.arrays["ensemble:weights"].set(np.asarray([w/scale for w in member_weights], np.float64))
    for request in requests:
        if request.thresholds:
            storage.arrays[f"{request.field}:thresholds"].set(np.asarray(request.thresholds, np.float32))
        if request.percentiles:
            storage.arrays[f"{request.field}:percentiles"].set(np.asarray(request.percentiles, np.float32))
    return PreparedProductFrame(fields=fields, requests=requests, storage=storage, array_module=array_module, member_weights=member_weights)


_RAIN_SOURCE = r'''
extern "C" __global__ void ensemble_rain_snapshot(
    const float *rain, float *history, unsigned int *invalid,
    unsigned long long cells, int members, int capacity, int slot, int previous) {
    unsigned long long point = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = cells * (unsigned long long)members;
    if (point >= total) return;
    unsigned long long member = point / cells, cell = point % cells;
    float value = rain[point];
    if (!isfinite(value) || (previous >= 0 && value < history[(member * capacity + previous) * cells + cell]))
        atomicOr(invalid, 1U);
    history[(member * capacity + slot) * cells + cell] = value;
}
extern "C" __global__ void ensemble_rain_window(
    const float *history, float *output, unsigned long long cells,
    int members, int capacity, int current, int earlier) {
    unsigned long long point = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= cells * (unsigned long long)members) return;
    unsigned long long member = point / cells, cell = point % cells;
    unsigned long long base = member * capacity * cells + cell;
    output[point] = __fsub_rn(history[base + (unsigned long long)current * cells],
                            history[base + (unsigned long long)earlier * cells]);
}
'''


def rain_memory_plan(shape, *, members, output_interval_ticks, window_ticks,
                     reserved_bytes=0):
    """Exact bounded cumulative-rain history and member window allocations."""
    members = _positive_int(members, "members")
    shape = tuple(_positive_int(n, "rain shape") for n in shape)
    if len(shape) != 2:
        raise ValueError("rain history needs a two-dimensional grid")
    interval = _positive_int(output_interval_ticks, "output interval ticks")
    windows = tuple(_positive_int(n, "rain window ticks") for n in window_ticks)
    if not windows or len(set(windows)) != len(windows):
        raise ValueError("rain windows must be nonempty and unique")
    if any(window % interval for window in windows):
        raise ValueError("rain windows must end at retained output ticks; interpolation would change the requested accumulation")
    capacity = max(windows) // interval + 1
    specs = [BatchArraySpec("rain:history", (capacity,) + shape, "member"),
             BatchArraySpec("rain:invalid", (1,), "shared", "uint32")]
    specs.extend(BatchArraySpec(f"rain:window:{window}", shape, "member") for window in windows)
    return BatchMemoryPlan(tuple(specs), reserved_bytes=reserved_bytes)


class RainWindowHistory:
    """GPU rolling QPF at exact fixed-clock output ticks, with bounded storage.

    Capture starts at forecast tick zero. Incomplete 1/3/6 hour windows are
    unavailable; no partial window is mislabeled. A cumulative counter reset
    or nonfinite member is refused instead of becoming a negative QPF field.
    The counter must include all configured precipitation providers before
    capture. This class never reads or updates the providers' accumulators.
    """

    def __init__(self, *, shape, members, output_interval_ticks, window_ticks,
                 available_bytes, array_module=None, reserved_bytes=0):
        if array_module is None:
            import cupy as array_module
        self._xp = array_module
        self.members = _positive_int(members, "members")
        self.interval = _positive_int(output_interval_ticks, "output interval ticks")
        self.windows = tuple(_positive_int(n, "rain window ticks") for n in window_ticks)
        plan = rain_memory_plan(shape, members=self.members,
                                output_interval_ticks=self.interval,
                                window_ticks=self.windows, reserved_bytes=reserved_bytes)
        self.storage = BatchStorage(plan, self.members, array_module=array_module,
                                    available_bytes=available_bytes)
        self.shape = tuple(shape)
        self.capacity = max(self.windows) // self.interval + 1
        self.device = int(array_module.cuda.runtime.getDevice())
        module = array_module.RawModule(code=_RAIN_SOURCE, options=("--std=c++17",))
        self._snapshot = module.get_function("ensemble_rain_snapshot")
        self._window = module.get_function("ensemble_rain_window")
        record_module("woof.ensemble.batch_products:rain-windows", source=_RAIN_SOURCE,
                      options=("--std=c++17",), module=module)
        self.tick = None
        self.frame = -1
        self.failed = False

    def capture(self, cumulative_rain, ticks):
        """Snapshot a const complete-roster cumulative precipitation field."""
        if self.failed:
            raise RuntimeError("rain history contains a rejected counter frame")
        if isinstance(ticks, (bool, np.bool_)):
            raise TypeError("rain capture ticks must be an integer")
        ticks = index(ticks)
        expected = 0 if self.tick is None else self.tick + self.interval
        if ticks != expected:
            raise ValueError(f"rain history expected tick {expected}, got {ticks}; a missing frame would make rolling windows incomplete")
        if int(self._xp.cuda.runtime.getDevice()) != self.device:
            raise RuntimeError("rain history launch uses a different current device")
        if (not isinstance(cumulative_rain, self._xp.ndarray)
                or cumulative_rain.dtype != np.dtype("float32")
                or not cumulative_rain.flags.c_contiguous
                or cumulative_rain.shape != (self.members,) + self.shape
                or int(cumulative_rain.device.id) != self.device):
            raise ValueError("cumulative rain needs resident contiguous float32 complete-roster storage")
        _refuse_overlap({"cumulative_rain": cumulative_rain}, self.storage.arrays)
        frame = self.frame + 1
        slot = frame % self.capacity
        previous = self.frame % self.capacity if self.frame >= 0 else -1
        cells = prod(self.shape)
        invalid = self.storage.arrays["rain:invalid"]
        invalid.fill(0)
        self._snapshot(((cells * self.members + 255) // 256,), (256,),
                       (cumulative_rain, self.storage.arrays["rain:history"], invalid,
                        np.uint64(cells), np.int32(self.members), np.int32(self.capacity),
                        np.int32(slot), np.int32(previous)))
        if int(invalid.get()[0]):
            self.failed = True
            raise ValueError("cumulative rain reset or became nonfinite; rolling QPF would be invalid")
        self.tick, self.frame = ticks, frame

    def window(self, window_ticks):
        """Return an allocated member field after one GPU subtraction launch."""
        window = _positive_int(window_ticks, "rain window ticks")
        if window not in self.windows:
            raise ValueError(f"rain window {window} was not allocated")
        if self.failed or self.tick is None or self.tick < window:
            raise ValueError(f"rain window {window} has no complete retained history")
        if int(self._xp.cuda.runtime.getDevice()) != self.device:
            raise RuntimeError("rain history launch uses a different current device")
        output = self.storage.arrays[f"rain:window:{window}"]
        cells = prod(self.shape)
        self._window(((cells * self.members + 255) // 256,), (256,),
                     (self.storage.arrays["rain:history"], output, np.uint64(cells),
                      np.int32(self.members), np.int32(self.capacity),
                      np.int32(self.frame % self.capacity),
                      np.int32((self.frame - window // self.interval) % self.capacity)))
        return output


def write_product_frame(path, products, *, valid_time, latitude, longitude,
                        global_attrs=None):
    """Write aggregate fields through the Rust classic NetCDF emitter.

    Only requested products leave the device. This does not manufacture
    member wrfouts for rendering. Latitude/longitude are already prepared
    host static fields. Renderer support for this schema is a separate door.
    """
    from woof.io.classic_product import ClassicProduct
    if products.calls < 1:
        raise ValueError("product frame has not been reduced; writing allocation zeros would misrepresent the ensemble")
    xp = products._xp
    coordinates = {"XLAT": np.asarray(latitude), "XLONG": np.asarray(longitude)}
    shapes = {tuple(array.shape[1:]) for array in products.fields.values()}
    if len(shapes) != 1:
        raise ValueError("one product frame needs one common diagnostic grid")
    shape = shapes.pop()
    if len(shape) != 2 or any(a.shape != shape for a in coordinates.values()):
        raise ValueError("product frame coordinates must match its two-dimensional grid")
    with ClassicProduct(path) as writer:
        writer.createDimension("south_north", shape[0])
        writer.createDimension("west_east", shape[1])
        writer.setncatts(dict(global_attrs or {}))
        writer.setncattr("ensemble_contract", PRODUCT_CONTRACT)
        writer.setncattr("ensemble_members", products.members)
        writer.setncattr("valid_time", str(valid_time))
        writer.setncattr("spread_ddof", 1)
        from woof.ensemble.member_weights import weight_receipt
        import json
        writer.setncattr("ensemble_weighting", json.dumps(weight_receipt(
            getattr(products, "member_order", range(products.members)), getattr(products, "member_weights", None)), sort_keys=True))
        writer.setncattr("probability_scale", "fraction")
        for name, values in coordinates.items():
            writer.createVariable(name, "float32", ("south_north", "west_east"))[:] = values
        for request in products.requests:
            field = request.field
            for kind in ("mean", "spread", "min", "max", "finite_count",
                         *(("pmm",) if f"{field}:pmm" in products.outputs else ())):
                name = f"{field}_{kind}"
                array = products.outputs[f"{field}:{kind}"]
                variable = writer.createVariable(name, array.dtype, ("south_north", "west_east"))
                variable.units = "members" if kind == "finite_count" else request.units
                variable.ensemble_product = kind
                variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
            if request.thresholds:
                threshold_dim = f"{field}_threshold"
                writer.createDimension(threshold_dim, len(request.thresholds))
                variable = writer.createVariable(f"{field}_thresholds", "float32", (threshold_dim,))
                variable.units = request.units
                variable[:] = np.asarray(request.thresholds, np.float32)
                variable = writer.createVariable(f"{field}_probability", "float32", (threshold_dim, "south_north", "west_east"))
                variable.units = "1"
                variable.comparison = request.comparison
                array = products.outputs[f"{field}:probability"]
                variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
                if request.paintball:
                    words_dim = f"{field}_member_word"
                    writer.createDimension(words_dim, (products.members + 63) // 64)
                    variable = writer.createVariable(f"{field}_paintball", "uint64", (threshold_dim, words_dim, "south_north", "west_east"))
                    variable.bit_order = "word * 64 + least-significant-bit index is member index"
                    array = products.outputs[f"{field}:paintball"]
                    variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
                if f"{field}:nmep" in products.outputs:
                    radius_dim = f"{field}_nmep_radius"
                    writer.createDimension(radius_dim, len(request.nmep_km))
                    variable = writer.createVariable(f"{field}_nmep_radius_km", "float32", (radius_dim,))
                    variable.units = "km"
                    variable[:] = np.asarray(request.nmep_km, np.float32)
                    variable = writer.createVariable(f"{field}_nmep", "float32",
                                                     (radius_dim, threshold_dim, "south_north", "west_east"))
                    variable.units = "1"
                    variable.comparison = request.comparison
                    variable.ensemble_product = "nmep"
                    variable.neighbourhood_contract = NEIGHBOURHOOD_CONTRACT
                    variable.grid_spacing_m = request.grid_spacing_m
                    array = products.outputs[f"{field}:nmep"]
                    variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
                if request.spaghetti:
                    member_dim, row_dim, col_dim = f"{field}_member", f"{field}_cell_y", f"{field}_cell_x"
                    for dim, size in ((member_dim, products.members), (row_dim, shape[0] - 1), (col_dim, shape[1] - 1)):
                        writer.createDimension(dim, size)
                    variable = writer.createVariable(f"{field}_spaghetti", "uint8", (threshold_dim, member_dim, row_dim, col_dim))
                    variable.corner_order = "bits 0,1,2,3: top-left,top-right,bottom-right,bottom-left; 255 missing"
                    array = products.outputs[f"{field}:spaghetti"]
                    variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
            if f"{field}:lpmm" in products.outputs:
                variable = writer.createVariable(f"{field}_lpmm", "float32", ("south_north", "west_east"))
                variable.units = request.units
                variable.ensemble_product = "lpmm"
                variable.lpmm_radius_km = request.lpmm_km
                variable.neighbourhood_contract = NEIGHBOURHOOD_CONTRACT
                variable.grid_spacing_m = request.grid_spacing_m
                array = products.outputs[f"{field}:lpmm"]
                variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
            if request.postage_stamp:
                member_dim = f"{field}_member"
                if member_dim not in writer.dimensions:
                    writer.createDimension(member_dim, products.members)
                variable = writer.createVariable(f"{field}_members", "float32", (member_dim, "south_north", "west_east"))
                variable.units = request.units
                variable.ensemble_product = "postage_stamp_source"
                labels, families = _member_stamp_metadata(products)
                if labels is not None:
                    variable.member_labels = json.dumps(labels)
                if families is not None:
                    variable.member_families = json.dumps(families)
                array = products.outputs[f"{field}:members"]
                variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
        # Experimental, opt-in (PERCENTILE_LEVELS): one plane per level along {field}_percentile_level, written after
        # every other variable of every field, so a file with percentiles keeps the switch-off file's variables in
        # their order (only the header grows). THE BREAKAGE THIS PREVENTS (fold check of 13 Dec 2026): written beside
        # each field, the percentile variables moved every later variable's place in the file.
        for request in products.requests:
            field = request.field
            if f"{field}:percentile" not in products.outputs:
                continue
            level_dim = f"{field}_percentile_level"
            levels = np.asarray(request.percentiles, np.float32)
            writer.createDimension(level_dim, len(levels))
            variable = writer.createVariable(f"{field}_percentiles", "float32", (level_dim,))
            variable.units = "percent"
            variable[:] = levels
            variable = writer.createVariable(f"{field}_percentile", "float32",
                                             (level_dim, "south_north", "west_east"))
            variable.units = request.units
            variable.ensemble_product = "percentile"
            variable.percentile_method = ("numpy linear (Hyndman-Fan type 7) across members; unequal member "
                                          "weights: positions (S - w/2 - w0/2) / (W - w0/2 - wn/2)")
            array = products.outputs[f"{field}:percentile"]
            variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
    return path


def _member_stamp_metadata(products):
    """Per-member postage-stamp labels and family lines, or (None, None) when the products name no members.

    A stamp's label stands in its title where "Member N" stood and its family leads the subtitle line. Both are built
    from what a member record says about the member, never copied from the record: a lineage record's own "label" is
    its canonical JSON identity, and its "parent_family" ("ai" or "physics") sorts members for family products.
    Breakage this prevents (36-member wofs ladder, GFS 2026-12-08 00Z, 3 km, 300 x 300 km): every stamp was titled
    with that JSON ('{"cycle":"2026-12-08T00","donor"...', '{"branch":{"kind":"initialized-che...') under the
    subtitle "physics". Each member is now "Member N", N its number in the run's order (see _stamp_order_numbers);
    a record's own plain label is kept. The family line names what tells the members apart: the member's family (its
    named family, else its start source) where families differ, its source member where those differ, and its start
    cycle where cycles differ ("Init 7 Dec 18Z" on a one-source time-lagged ladder: "Init" and the day first, as a valid
    time is written beside it). With nothing to tell apart it is left off.
    """
    count = int(products.members)
    explicit_labels = getattr(products, "member_labels", None)
    explicit_families = getattr(products, "member_families", None)
    if explicit_labels is not None or explicit_families is not None:
        labels = [_stamp_text(v) for v in (explicit_labels or [""] * count)]
        families = [_stamp_family(v) for v in (explicit_families or [""] * count)]
        if len(labels) != count or len(families) != count:
            raise ValueError("member_labels and member_families must match ensemble member count")
        if any(labels) or any(families):
            return labels, families
        return None, None
    metadata = getattr(products, "member_metadata", None)
    if not metadata or len(metadata) != count:
        return None, None
    rows = [row if isinstance(row, dict) else {} for row in metadata]
    numbers = _stamp_order_numbers(rows)
    labels = []
    for number, row in zip(numbers, rows):
        label = next((text for text in (_stamp_text(row.get(k)) for k in ("member_label", "label", "key", "member_tag"))
                      if text), "")
        labels.append(label or f"Member {number}")
    named = []
    for row in rows:
        provenance = _stamp_provenance(row)
        named.append(next((text for text in (_stamp_family(v) for v in (
            row.get("family"), provenance.get("family"), row.get("parent_family"), provenance.get("parent_family")))
            if text), ""))
    starts = [(name or source, source_member, cycle)
              for name, (source, source_member, cycle) in zip(named, (_stamp_start(row) for row in rows))]
    differ = [len({start[i] for start in starts}) > 1 for i in range(3)]
    # The family line shares a 480 px stamp's row with the valid time, and a line too long for it falls back to the
    # bare valid time on every stamp of the frame (a source with a dated cycle, "GFS 7 Dec 18Z | 2026-12-08_01:00:00",
    # did on a 300 km grid). So the line names only what tells members apart, and the cycle's day only when nothing
    # else is on the line.
    whole_date = len({start[2][:10] for start in starts}) > 1 and not (differ[0] or differ[1])
    families = []
    for family, source_member, cycle in starts:
        parts = [family if differ[0] else ""]
        if differ[1] and source_member:
            parts.append(source_member)
        if differ[2] and cycle:
            text = _stamp_cycle(cycle, whole_date=whole_date)
            # Alone on the line the cycle says what it is, as a map's own subtitle does ("Init 7 Dec 18Z").
            parts.append(text if any(parts) else f"Init {text}")
        families.append(" ".join(part for part in parts if part))
    return labels, (families if any(families) else None)


#: Member-record words for the kind of parent model (lineage.FAMILIES): they group members for family products and
#: name nothing a reader of a stamp would know.
_STAMP_INTERNAL_FAMILIES = frozenset(("ai", "physics"))
#: A ladder member's variant is named "m<order index, 4 digits>-<physics arm>" (wofs_recipe.ensemble_table); a roster
#: built again from part of those variants carries each name as the member's physics arm.
_STAMP_VARIANT_MEMBER = re.compile(r"m(\d{4})-")
_STAMP_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _stamp_text(value):
    """A label as a stamp draws it, or "" for a value that is not one line of display text. A string that is a JSON
    object or array (a member record's canonical identity, whole or cut) is never a label."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text or text[0] in "{[" or "\n" in text or "\r" in text:
        return ""
    return text


def _stamp_family(value):
    """A family as a stamp's subtitle draws it: a source id in capitals (gfs -> GFS); "" for an internal word."""
    text = _stamp_text(value)
    if text.lower() in _STAMP_INTERNAL_FAMILIES:
        return ""
    return text.upper() if re.fullmatch(r"[a-z][a-z0-9.-]*", text) else text


def _stamp_provenance(row):
    return row.get("provenance") if isinstance(row.get("provenance"), dict) else {}


def _stamp_start(row):
    """(source, source member, cycle) a member started from, each "" when its record does not say."""
    provenance = _stamp_provenance(row)
    source = _stamp_family(row.get("source")) or _stamp_family(provenance.get("source"))
    member = _stamp_text(row.get("source_member")) or _stamp_text(provenance.get("source_member"))
    cycle = _stamp_text(row.get("cycle")) or _stamp_text(provenance.get("cycle"))
    if not re.match(r"\d{4}-\d{2}-\d{2}[T ]\d{2}", cycle):
        cycle = ""
    return source, member, cycle[:13]


def _stamp_cycle(cycle, *, whole_date):
    """A start cycle as "18Z", or "7 Dec 18Z" when the members' cycles fall on more than one day: day, month, hour,
    the order the valid time beside it is written in ("Valid Tue 8 Dec 01Z")."""
    hour = f"{cycle[11:13]}Z"
    if not whole_date:
        return hour
    return f"{int(cycle[8:10])} {_STAMP_MONTHS[int(cycle[5:7]) - 1]} {hour}"


def _stamp_order_numbers(rows):
    """Each member's number from 1 as the run's order counts it: its place in this roster, unless every member's
    physics arm names a distinct ladder variant (m0003-base is the order's member 4). Breakage this prevents: an
    ensemble that went on without the members whose start could not be built runs the kept members as a roster of
    their own, numbered from 0, and its stamps called the order's member 4 "Member 2"."""
    numbers = []
    for row in rows:
        recipe = row.get("perturbation_recipe") if isinstance(row.get("perturbation_recipe"), dict) else {}
        arm = row.get("physics_arm", recipe.get("physics_arm"))
        found = _STAMP_VARIANT_MEMBER.match(arm) if isinstance(arm, str) else None
        if found is None:
            return list(range(1, len(rows) + 1))
        numbers.append(int(found.group(1)) + 1)
    return numbers if len(set(numbers)) == len(numbers) else list(range(1, len(rows) + 1))

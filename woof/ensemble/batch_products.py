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
#: The amounts of snowfall maps, mm of snow at 1, 2, 4, 6, 8 and 12 in: the advisory and warning amounts forecasters
#: brief (the hex route's snow fields use 1, 4, 8 and 12 in: rustwx-calc EXCEEDANCE_MM).
_SNOWFALL = (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)
DEFAULT_THRESHOLDS = {
    "qpf_1h": ("mm", (1.0, 5.0, 10.0, 25.0, 50.8)),
    "qpf_3h": ("mm", (5.0, 10.0, 25.0, 50.0)),
    "qpf_6h": ("mm", (10.0, 25.0, 50.0, 100.0)),
    # 1 to 8 in over 24 h and 1 to 12 in over 48 h, the amounts flood warnings are written in; made every six hours
    # from hour 24 (LONG_WINDOW_EVERY_HOURS), as the single run makes its long windows.
    "qpf_24h": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2)),
    "qpf_48h": ("mm", (25.4, 50.8, 101.6, 152.4, 203.2, 254.0, 304.8)),
    "wind10": ("m s-1", (10.0, 15.0, 20.0, 25.0)),
    "gust": ("m s-1", (15.0, 20.0, 25.0, 30.0)),
    "refl": ("dBZ", (20.0, 35.0, 40.0, 50.0)),
    "temperature2": ("K", (273.15, 303.15, 308.15)),
    "dewpoint2": ("K", (273.15, 293.15, 298.15)),
    "rain_total": ("mm", (25.0, 50.8, 101.6, 152.4, 203.2, 254.0, 304.8)),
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
    # Snow, sleet and rain by type (ensemble/precip_type.py). THE BREAKAGE THIS CLOSES (23 Nov 2026, and again on the
    # 20 Dec 2026 list): a winter ensemble drew freezing rain and ice and no snow or sleet unless --products carried
    # the `experimental` keyword, which a storm-scale roster's pooled maps never did. Liquid amounts are at 0.1, 0.25,
    # 0.5 and 1 in; sleet (liquid) from a trace (0.01 in) to 0.5 in, the ice-accretion ladder's 0.1/0.25/0.5 in; a
    # type's chance is its members' share at the valid time (flag 0/1, >= 0.5). None of them is drawn at an hour with
    # no snow, sleet, freezing rain, snow cover or near-freezing air in any member (:func:`frame_requests`).
    "snow_10to1_total": ("mm", _SNOWFALL),
    "snow_kuchera_total": ("mm", _SNOWFALL),
    "snow_nbm_total": ("mm", _SNOWFALL),
    "snow_liquid_total": ("mm", (2.54, 6.35, 12.7, 25.4)),
    "ice_pellets_total": ("mm", (0.254, 2.54, 6.35, 12.7)),
    "rain_liquid_total": ("mm", (2.54, 12.7, 25.4)),
    "ptype_snow": ("1", (0.5,)),
    "ptype_ice_pellets": ("1", (0.5,)),
    "ptype_freezing_rain": ("1", (0.5,)),
    "ptype_rain": ("1", (0.5,)),
    # The land model's own snowfall (RUC SNOWFALLAC) on the snow ladder, and standing snow depth at 1, 6 and 12 in.
    "snow_model_total": ("mm", _SNOWFALL),
    "snow_depth": ("mm", (25.4, 152.4, 304.8)),
    # The single run's 24 h snowfalls and snow depth change, on the same ladders.
    "snow_10to1_24h": ("mm", _SNOWFALL),
    "snow_kuchera_24h": ("mm", _SNOWFALL),
    "snow_nbm_24h": ("mm", _SNOWFALL),
    "snow_model_24h": ("mm", _SNOWFALL),
    "snow_depth_change": ("mm", (25.4, 152.4, 304.8)),
    # The severe-weather and pressure maps a single run draws, made on the GPU from each member's own column at whole
    # hours (woof.ensemble.severe), and the hail and lightning rows of members that write them. CAPE at 500 to
    # 3000 J kg-1, 0-6 km shear at about 30, 40 and 50 kt, HAILCAST hail at 1 and 2 in, LTG3 at the amounts it is
    # scored at (verify/ensemble/core.py). An amount no member reaches is not drawn (:func:`frame_requests`). THE
    # BREAKAGE THIS CLOSES (20 Dec 2026 list): an ensemble had no map of any of them.
    "sbcape": ("J kg-1", (500.0, 1000.0, 2000.0, 3000.0)),
    "mlcape": ("J kg-1", (500.0, 1000.0, 2000.0, 3000.0)),
    "mucape": ("J kg-1", (500.0, 1000.0, 2000.0, 3000.0)),
    "srh_0_1km": ("m2 s-2", (100.0, 200.0, 300.0)),
    "srh_0_3km": ("m2 s-2", (150.0, 300.0, 450.0)),
    "shear_0_6km": ("m s-1", (15.0, 20.0, 25.0)),
    "stp_fixed": ("1", (1.0, 3.0, 5.0)),
    "hail": ("mm", (25.4, 50.8)),
    "ltg3": ("flashes km-2 5min-1", (0.5, 1.0, 2.0)),
    "mslp": ("hPa", (980.0, 990.0, 1000.0)),
    "z500": ("m", (5400.0, 5580.0, 5760.0, 5880.0)),
}

#: The fields :mod:`woof.ensemble.severe` makes and the hail and lightning rows: made at whole hours, and left out of an
#: hour in which no member reaches the field's first amount. Sea-level pressure and 500 hPa height are drawn every hour.
SEVERE_FIELDS = ("sbcape", "mlcape", "mucape", "srh_0_1km", "srh_0_3km", "shear_0_6km", "stp_fixed", "hail", "ltg3")
HOURLY_FIELDS = (*SEVERE_FIELDS, "mslp", "z500")

#: The fields of the winter group: drawn together, at the hours :func:`winter_weather` finds winter weather in a member.
WINTER_FIELDS = tuple(name for name in DEFAULT_THRESHOLDS if name.startswith(("snow_", "ptype_", "freezing_rain_",
                                                                              "ice_"))) + ("rain_liquid_total",)
#: The members' planes that say an hour has winter weather: any value above zero ...
_WINTER_SIGNS = ("snow_liquid_total", "ice_pellets_total", "snow_depth", "snow_model_total", "ptype_snow",
                 "ptype_ice_pellets", "ptype_freezing_rain", "freezing_rain_total", "freezing_rain_rate")
#: ... but a hailstorm leaves snow by these counts (the land model takes hail on the ground for snow, and a little ice
#: falls with it), so an amount of snow says so from 1 in, the first amount on its chance maps; near freezing the air
#: does at once. THE BREAKAGE THIS PREVENTS (Florida, 20 Aug 2026, 33 C, 4 mm of hail, 0.2 mm of ice): 89 empty maps
#: of snow, sleet and ice an hour beside 161 with weather on them.
_WINTER_FROM = {"snow_depth": _SNOWFALL[0], "snow_model_total": _SNOWFALL[0], "snow_liquid_total": _SNOWFALL[0] / 10}
#: ... or 2 m air at or below this (K).
_WINTER_AIR_K = 275.15

#: The planes :func:`frame_signs` reads.
SIGN_FIELDS = (*_WINTER_SIGNS, "temperature2", "qpf_1h", "rain_total", "qpf_24h", "qpf_48h", *SEVERE_FIELDS)

#: Every field a request may name.
PRODUCT_THRESHOLDS = dict(DEFAULT_THRESHOLDS)

#: The heavy-rain amounts of the default table: 2 in within an hour, 2 to 12 in since the start, 1 to 8 in over 24 h and
#: 1 to 12 in over 48 h. An amount above a field's first (:data:`_ALWAYS_DRAWN`) is drawn from the hour a member reaches
#: it (:func:`frame_requests`).
HEAVY_RAIN_THRESHOLDS = {
    "qpf_1h": ("mm", (50.8,)),
    "qpf_24h": DEFAULT_THRESHOLDS["qpf_24h"],
    "qpf_48h": DEFAULT_THRESHOLDS["qpf_48h"],
    "rain_total": ("mm", (50.8, 101.6, 152.4, 203.2, 254.0, 304.8)),
}
#: Rain amounts drawn at every hour, whether or not a member reaches them; the rest follow the members.
_ALWAYS_DRAWN = {"qpf_1h": 25.0, "rain_total": 25.0, "qpf_24h": 25.4, "qpf_48h": 25.4}
#: The fields whose amounts follow the members, each with a largest value in the hour's signs (``rain_max``).
_FOLLOWS_MEMBERS = (*_ALWAYS_DRAWN, *SEVERE_FIELDS)
#: The rain windows longer than six hours, and the hours (since the start) they are made at: every sixth from the
#: window's own length, the single run's long-window cadence (precip_type.DAY_WINDOW_EVERY_HOURS).
LONG_RAIN_WINDOWS = {"qpf_24h": 24, "qpf_48h": 48}
LONG_WINDOW_EVERY_HOURS = 6


def with_heavy_rain_products(requests):
    """The same requests with :data:`HEAVY_RAIN_THRESHOLDS`: its amounts join a field already asked for, above that
    field's own, and its 24 h and 48 h windows join the set. Requests that hold them already (the default table does)
    are returned as the same objects."""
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


def frame_signs(fields, xp):
    """What :func:`frame_requests` needs to know of one member pack's planes: ``{"winter": bool, "rain_max": {field:
    largest value}}``, the second for the rain amounts and the severe fields.

    Reduced where the planes are (``xp``), so a resident member reads back a few words, not its fields."""
    def largest(name):
        value = float(xp.nanmax(xp.where(xp.isfinite(fields[name]), fields[name], -xp.inf)))
        return value if isfinite(value) else None

    winter = any(name in fields and (value := largest(name)) is not None and value > 0.0
                 and value >= np.float32(_WINTER_FROM.get(name, 0.0)) for name in _WINTER_SIGNS)
    if not winter and "temperature2" in fields:
        plane = fields["temperature2"]
        winter = bool(xp.any(xp.isfinite(plane) & (plane <= np.float32(_WINTER_AIR_K))))
    return {"winter": winter, "rain_max": {name: largest(name) for name in _FOLLOWS_MEMBERS if name in fields}}


def merged_signs(earlier, new):
    """The signs of a frame's packs together (a frame without signs keeps every product)."""
    if earlier is None:
        return new
    rain = dict(earlier["rain_max"])
    for name, value in new["rain_max"].items():
        rain[name] = value if rain.get(name) is None else rain[name] if value is None else max(rain[name], value)
    return {"winter": bool(earlier["winter"] or new["winter"]), "rain_max": rain}


#: Neighbourhood chances of amounts over hours are drawn at whole hours; reflectivity's and updraft helicity's at every
#: frame.
_HOURLY_NEIGHBOURHOODS = ("qpf_1h", "qpf_3h", "qpf_6h", "qpf_24h", "qpf_48h", "rain_total")


def whole_hour(valid_time, start=None):
    """Whether a frame is a whole number of hours after ``start`` (no start: on the clock's full hour).

    THE BREAKAGE THIS PREVENTS (23 Dec 2026): the clock alone decided, so a run from 21:30 got the rain chances within
    40 km at none of its 30 hours."""
    clock = [re.search(r"\d:(\d\d):(\d\d)(?=$|[Z+.])", str(text)) for text in (valid_time, start)]
    minutes = [None if found is None else 60 * int(found[1]) + int(found[2]) for found in clock]
    return minutes[0] is None or minutes[0] == (minutes[1] or 0)


def frame_requests(requests, signs, *, valid_time=None, start=None):
    """``(requests, rows)``: the products this hour draws, and one availability row for each product it leaves out.

    Three things are left out, all of which would be blank maps on every page: the winter group at an hour with no
    winter weather in any member, an amount of heavy rain, CAPE, helicity, shear, hail or lightning no member reaches,
    and a severe field whose first amount no member reaches. THE COST THIS PREVENTS: these rows are in every run, and a
    July ensemble would draw about as many blank maps again as real ones, a January one the severe maps.
    At a frame between whole hours since ``start`` (:func:`whole_hour`) a rain amount has no neighbourhood chance."""
    from dataclasses import replace
    if valid_time is not None and not whole_hour(valid_time, start):
        requests = tuple(without_neighbourhood(r) if r.field in _HOURLY_NEIGHBOURHOODS else r for r in requests)
    if not signs:
        return tuple(requests), []
    kept, rows = [], []
    for request in requests:
        if request.field in WINTER_FIELDS and not signs["winter"]:
            rows.append({"field": request.field, "product": "all", "status": "not drawn",
                         "reason": "no member has snow, sleet, freezing rain, snow cover or air near freezing at this time"})
            continue
        top = signs["rain_max"].get(request.field)
        first = _ALWAYS_DRAWN.get(request.field)
        if request.field in SEVERE_FIELDS and request.field in signs["rain_max"] and request.thresholds:
            first = min(request.thresholds)
            if request.comparison in ("ge", "gt") and (top is None or top < first):
                rows.append({"field": request.field, "product": "all", "status": "not drawn",
                             "reason": f"no member reaches {first:g} {request.units} at this time"})
                continue
        if first is not None and request.comparison in ("ge", "gt"):
            reached = tuple(value for value in request.thresholds
                            if value <= float(np.float32(first)) or (top is not None and value <= top))
            left = tuple(value for value in request.thresholds if value not in reached)
            if left and reached:
                rows.append({"field": request.field, "product": "probability", "status": "not drawn",
                             "thresholds": list(left), "reason": "no member reaches these amounts at this time"})
                request = replace(request, thresholds=reached)
        kept.append(request)
    return tuple(kept), rows


#: Which way a field counts; "ge" where it is not named. Humidity counts at or below its limits (15, 20 and 30 percent are
#: fire-weather limits): counted at or above, the map was one solid colour and the driest places were its blank ones.
DEFAULT_COMPARISONS = {"humidity2": "le", "visibility": "lt", "mslp": "lt", "temperature2_below_freezing": "lt", "ice_accretion": "gt", "ice_accretion_horizontal": "gt"}

#: The least value a member brings to the mean, the spread and the matched means of a field (rw-wrfbatch
#: ensemble_reduce.rs counted_from, the same table). Echo below 0 dBZ counts as 0: the cloud schemes write "no echo" as 0
#: (NSSL), -20, -35 or -99 dBZ, and averaged as written that word alone made a spread of 11 dB under a clear sky with one
#: NSSL member of ten, and ranked faint echo in every member above the storms that three of twelve members had. The
#: smallest and largest member, chances, paintballs and stamps keep the members' own values.
COUNTED_FROM = {"refl": 0.0}


def counted_from(field):
    """``COUNTED_FROM``'s value for a field, or minus infinity: every value counts as it is."""
    return COUNTED_FROM.get(field, -np.inf)


#: Ensemble percentile maps (experimental, opt-in through the `percentile` products keyword: production.products_percentile):
#: the low and high cases of rain, 10 m wind and gust beside the mean. The levels are percent; the 50th is the median.
#: Definition (batch_products._PERCENTILE_SOURCE and rw-wrfbatch ensemble_reduce.rs, one arithmetic): numpy's default
#: percentile ("linear", Hyndman and Fan type 7) across the members of each cell; with unequal member weights Akinshin's
#: weighted type 7 (_PERCENTILE_SOURCE's comment), which is type 7 when the weights are equal. A cell where any member is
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

    The table is DEFAULT_THRESHOLDS, the winter fields included. ``experimental`` asked for them when they were
    opt-in; it changes nothing now and is accepted for callers that still pass it.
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
    table = PRODUCT_THRESHOLDS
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
    int paintball_enabled, const double *weights, int weighted, float lowest) {
    // lowest: the least value a member brings to the mean and the spread (COUNTED_FROM), minus infinity for most fields.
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
            double counted = (double)(x < lowest ? lowest : x);
            total = __dadd_rn(total, weighted ? __dmul_rn(w, counted) : counted);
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
        float x = values[(unsigned long long)member * cells + cell];
        double delta = __dsub_rn((double)(x < lowest ? lowest : x), average);
        double squared = __dmul_rn(delta, delta);
        deviations = __dadd_rn(deviations, weighted ? __dmul_rn(weights[member], squared) : squared);
    }
    float missing = __int_as_float(0x7fc00000);
    bool complete = finite == (unsigned int)members;
    mean[cell] = complete ? __double2float_rn(average) : missing;
    double spread_denominator = weighted ? __ddiv_rn(__dmul_rn(2.0, pair_mass), mass) : (double)(members - 1);
    // One member with all the weight has no spread (0 / 0).
    spread[cell] = complete ? (!(spread_denominator > 0.0) ? 0.0f :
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
#: x(k) + (h - k) (x(k+1) - x(k)); the interpolation is numpy's _lerp (from the nearer end).
#: Unequal weights w: the weighted type 7 of Akinshin (arXiv 2304.07265). The members lie end to end in the order of their
#: values, each as long as its weight, W long in all; the percentile is the mean of what lies in the window of length
#:     L = sum(w^2) / W   that begins at   (W - L) p / 100,
#: each value counted by the length of it inside the window. With equal weights L is one member and the window holds
#: x(k) and x(k+1): type 7 again. Members of one value lie in the order of their weights and every sum runs in that
#: order, so the numbering of the members changes no bit; a member of small weight moves the result by a small amount
#: only. (Until 3.0.20 the members stood at points of a line: which of several dry members was listed last moved the 90th
#: percentile of rain by up to 5.7 mm, and an outlier with a billionth of the weight moved it from 8.10 to 8.55.)
#: Every double operation is an explicit _rn intrinsic, so no contraction differs from the Rust reducer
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
// The member after `last` (-1: the first) in the order of value, then weight, then place; -1 when there is none.
// A member of no weight has no length and is passed over.
__device__ __forceinline__ int pct_next(const float *values, const double *weights, unsigned long long cells,
                                        unsigned long long cell, int members, int last) {
    int next = -1;
    float xl = 0.0f, xn = 0.0f;
    double wl = 0.0, wn = 0.0;
    if (last >= 0) { xl = values[(unsigned long long)last * cells + cell]; wl = weights[last]; }
    for (int m = 0; m < members; ++m) {
        double w = weights[m];
        if (!(w > 0.0)) continue;
        float x = values[(unsigned long long)m * cells + cell];
        if (last >= 0 && !(xl < x || (xl == x && (wl < w || (wl == w && last < m))))) continue;
        if (next < 0 || x < xn || (x == xn && w < wn)) { next = m; xn = x; wn = w; }
    }
    return next;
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
    // Weighted: the whole length W and the window's, summed in the members' order of value.
    double total = 0.0, squares = 0.0;
    for (int m = pct_next(values, weights, cells, cell, members, -1); m >= 0;
         m = pct_next(values, weights, cells, cell, members, m)) {
        total = __dadd_rn(total, weights[m]);
        squares = __dadd_rn(squares, __dmul_rn(weights[m], weights[m]));
    }
    double width = __ddiv_rn(squares, total);
    for (int l = 0; l < level_count; ++l) {
        double start = __dmul_rn(__ddiv_rn((double)levels[l], 100.0), __dsub_rn(total, width));
        double end = __dadd_rn(start, width);
        double left = 0.0, sum = 0.0, length = 0.0;
        for (int m = pct_next(values, weights, cells, cell, members, -1); m >= 0 && left < end;
             m = pct_next(values, weights, cells, cell, members, m)) {
            double right = __dadd_rn(left, weights[m]);
            double inside = __dsub_rn(right < end ? right : end, left > start ? left : start);
            if (inside > 0.0) {
                sum = __dadd_rn(sum, __dmul_rn(inside, (double)values[(unsigned long long)m * cells + cell]));
                length = __dadd_rn(length, inside);
            }
            left = right;
        }
        percentile[(unsigned long long)l * cells + cell] = __double2float_rn(__ddiv_rn(sum, length));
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
    A cell gets no more than its strongest member there and no less than its
    weakest. ``values`` are the members as they are counted (``counted_values``).
    """
    from woof.ensemble.member_weights import unequal_weights
    if member_weights is not None and not unequal_weights([float(w) for w in member_weights]):
        member_weights = None  # as the Rust reducer: rounding in a sum of equal masses picked the neighbour in the pool
    flat = mean.reshape(-1)
    indices = xp.flatnonzero(xp.isfinite(flat))
    source = values.reshape(-1)
    # Only the cells every member holds, the cells the ranks are made over: a whole-map member's values from outside
    # another member's core are not dealt to the cells inside it (58.8 mm of rain where no member had more than 25.2).
    finite = (xp.isfinite(values) & xp.isfinite(mean)[None]).reshape(-1)
    source_order = xp.argsort(-source[finite], kind="stable")
    pool = source[finite][source_order]
    out = xp.full(flat.shape, xp.nan, dtype=xp.float32)
    if indices.size and pool.size:
        order = xp.argsort(-flat[indices], kind="stable")
        ranks = flat[indices[order]]
        ranked = xp.arange(indices.size, dtype=xp.float64)
        if member_weights is None:
            picks = (ranked * (pool.size / indices.size)).astype(xp.int64)
        else:
            weights = xp.asarray(member_weights, dtype=xp.float64)
            mass = xp.broadcast_to(weights.reshape((-1,) + (1,) * (values.ndim - 1)), values.shape)
            mass = mass.reshape(-1)[finite][source_order]
            cumulative = xp.cumsum(mass)
            # The product in the Rust reducer's order: rank / n * mass picked the neighbour where a sum ends on a rank.
            picks = xp.minimum(xp.searchsorted(cumulative, ranked * (cumulative[-1] / indices.size), side="right"), pool.size - 1)
        draws = pool[picks]
        group = xp.cumsum(xp.concatenate((xp.asarray([True]), ranks[1:] != ranks[:-1]))) - 1
        draws = (xp.bincount(group, weights=draws) / xp.bincount(group))[group]
        out[indices[order]] = draws
        # NOAA's HREF rule (pmatch_mean). The ranks are made over the whole map at once: without it one member's 58.8 mm in
        # Mississippi was drawn in Kansas, 800 km away, where no member had more than 40.8.
        # A member of no weight does not count here either.
        held = values if member_weights is None else values[[i for i, w in enumerate(member_weights) if float(w) > 0]]
        out = xp.maximum(xp.minimum(out, held.max(axis=0).reshape(-1)), held.min(axis=0).reshape(-1))
    return out.reshape(mean.shape)


def counted_values(field, values, xp):
    """The members' values as the mean, the spread and the matched means count them (``COUNTED_FROM``)."""
    lowest = COUNTED_FROM.get(field)
    return values if lowest is None else xp.maximum(values, values.dtype.type(lowest))


# ---------------------------------------------------------------------------
# Neighbourhood products: NMEP (in every run) and localized PMM (opt-in per request)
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
#: The distance of the default neighbourhood chances: 25 miles, the SPC outlooks' own.
DEFAULT_NEIGHBOURHOOD_KM = 40.0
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


def default_neighbourhood_requests(requests, latitude, longitude, *, radii_km=(DEFAULT_NEIGHBOURHOOD_KM,), unavailable=None):
    """``(requests, reason)``: the chances within ``radii_km`` of a point attached to the neighbourhood table's fields.

    ``reason`` is None when they were attached, else why this grid (or this build, ``unavailable``) has none."""
    from woof.ensemble.pool import lattice_spacing_m
    requests = tuple(requests)
    if unavailable is not None:
        return requests, unavailable
    try:
        spacing = lattice_spacing_m(latitude, longitude)
    except ValueError as error:
        return requests, str(error)
    if min(radii_km) * 1000.0 < 2.0 * spacing:
        return requests, (f"{min(radii_km):g} km holds fewer than two cells of this {spacing / 1000.0:.1f} km grid")
    fields = {*DEFAULT_NEIGHBOURHOODS, *LONG_RAIN_WINDOWS}
    return with_neighbourhood_products(requests, grid_spacing_m=spacing,
                                       table={field: {"nmep_km": tuple(radii_km)} for field in fields}), None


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
    const float *values, double *order, long long cells, int members, float lowest) {
    long long cell = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    double total = 0.0;
    for (int m = 0; m < members; ++m) {
        float v = values[(long long)m * cells + cell];
        if (!isfinite(v)) { order[cell] = __longlong_as_double(0x7ff8000000000000LL); return; }
        total = __dadd_rn(total, (double)(v < lowest ? lowest : v));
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
    int ny, int nx, int members, int reach, double radius_sq, float lowest) {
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
            for (int m = 0; m < members; ++m) {
                float v = values[(long long)m * cells + p];
                count += nb_key(v < lowest ? lowest : v) >= candidate;
            }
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
        lowest = np.float32(counted_from(field))
        order_kernel(((cells + 255) // 256,), (256,), (values, order, np.int64(cells), np.int32(members), lowest))
        lpmm_kernel((cells,), (256,), (values, order, plane, np.int32(ny), np.int32(nx), np.int32(members),
                                       np.int32(int(np.floor(lpmm_cells))), np.float64(lpmm_cells * lpmm_cells), lowest))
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
    # The file's header names these weights (write_product_frame), or none when every member counts the same. THE BREAKAGE
    # THIS PREVENTS (23 Dec 2026): weighted maps were filed under "equal members", 1/N each.
    products.applied_weights = None if np.all(weights == weights[0]) else tuple(float(w) for w in np.asarray(member_weights, np.float64))
    for request in products.requests:
        values = products.fields[request.field]
        counted = counted_values(request.field, values, xp)
        w = device_weights.reshape((-1,) + (1,) * (values.ndim - 1))
        complete = xp.all(xp.isfinite(values), axis=0)
        mean = xp.sum(w * counted, axis=0)
        prefix = request.field + ":"
        products.outputs[prefix + "mean"][:] = xp.where(complete, mean, xp.nan)
        correction = float(1 - np.sum(weights ** 2))
        variance = xp.sum(w * (counted - mean) ** 2, axis=0)
        spread = xp.sqrt(variance / correction) if correction > 0 else xp.zeros_like(mean)
        products.outputs[prefix + "spread"][:] = xp.where(complete, spread, xp.nan)
        compare = {"ge": xp.greater_equal, "gt": xp.greater, "le": xp.less_equal, "lt": xp.less}[request.comparison]
        for position, threshold in enumerate(request.thresholds):
            products.outputs[prefix + "probability"][position] = xp.where(
                complete, xp.sum(w * compare(values, threshold), axis=0), xp.nan)
        if prefix + "pmm" in products.outputs:
            products.outputs[prefix + "pmm"][:] = probability_matched_mean(
                counted, products.outputs[prefix + "mean"], xp,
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
                    np.int32("ensemble:weights" in outputs), np.float32(counted_from(field)))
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
                    counted_values(request.field, self.fields[request.field], self._xp),
                    self.outputs[f"{request.field}:mean"], self._xp, self.member_weights)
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


#: What each field of the combined file is, in words, and the time its values belong to: "now" the valid time, a number
#: the hours that end at it, "start" everything since the start of the totals, "interval" the largest value since the
#: member's running maximum was last begun again.
FIELD_WORDS = {
    "qpf_1h": ("precipitation", 1), "qpf_3h": ("precipitation", 3), "qpf_6h": ("precipitation", 6),
    "qpf_24h": ("precipitation", 24), "qpf_48h": ("precipitation", 48),
    "rain_total": ("precipitation of every kind (liquid)", "start"),
    "wind10": ("10 m wind speed", "now"), "gust": ("10 m wind gust", "now"),
    "refl": ("largest reflectivity in the column", "now"),
    "temperature2": ("2 m temperature", "now"), "temperature2_below_freezing": ("2 m temperature", "now"),
    "dewpoint2": ("2 m dewpoint", "now"), "humidity2": ("2 m relative humidity", "now"),
    "visibility": ("visibility", "now"),
    "uh": ("2-5 km updraft helicity", "interval"), "uh01": ("0-1 km updraft helicity", "interval"),
    "uh02": ("0-2 km updraft helicity", "interval"), "uh03": ("0-3 km updraft helicity", "interval"),
    "freezing_rain_rate": ("freezing rain rate", "now"), "freezing_rain_total": ("freezing rain (liquid)", "start"),
    "ice_accretion": ("radial ice accretion, from the saved frames", "start"),
    "ice_accretion_horizontal": ("ice accretion on a flat surface, from the saved frames", "start"),
    "snow_10to1_total": ("snowfall, 10:1 (snow and sleet)", "start"),
    "snow_kuchera_total": ("snowfall, Kuchera ratio", "start"),
    "snow_nbm_total": ("snowfall, NBM snow ratio", "start"),
    "snow_model_total": ("snowfall, model snow (land model density)", "start"),
    "snow_liquid_total": ("snow (liquid)", "start"), "ice_pellets_total": ("sleet (liquid)", "start"),
    "rain_liquid_total": ("rain, not freezing", "start"), "snow_depth": ("snow depth", "now"),
    "snow_depth_change": ("snow depth change", "start"),
    "snow_10to1_24h": ("snowfall, 10:1 (snow and sleet)", 24), "snow_kuchera_24h": ("snowfall, Kuchera ratio", 24),
    "snow_nbm_24h": ("snowfall, NBM snow ratio", 24), "snow_model_24h": ("snowfall, model snow (land model density)", 24),
    "ptype_snow": ("snow falling (1) or not (0)", "now"), "ptype_ice_pellets": ("sleet falling (1) or not (0)", "now"),
    "ptype_freezing_rain": ("freezing rain falling (1) or not (0)", "now"),
    "ptype_rain": ("rain falling (1) or not (0)", "now"),
    "sbcape": ("surface-based CAPE", "now"), "mlcape": ("mixed-layer CAPE", "now"), "mucape": ("most-unstable CAPE", "now"),
    "srh_0_1km": ("0-1 km storm-relative helicity", "now"), "srh_0_3km": ("0-3 km storm-relative helicity", "now"),
    "shear_0_6km": ("0-6 km wind shear", "now"), "stp_fixed": ("significant tornado parameter (fixed layer)", "now"),
    "hail": ("HAILCAST hail diameter", "interval"), "ltg3": ("lightning threat", "interval"),
    "mslp": ("sea level pressure", "now"), "z500": ("500 hPa geopotential height", "now"),
}
_COMPARISON_WORDS = {"ge": "at or above", "gt": "above", "le": "at or below", "lt": "below"}


def _valid_moment(text):
    """A frame's valid time as a datetime and the form to write one back in, or None for a text of another form."""
    from datetime import datetime
    for form in ("%Y-%m-%d_%H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S+00:00"):
        try:
            return datetime.strptime(str(text), form), form
        except ValueError:
            continue
    return None


def field_description(field, valid_time, totals_since=None, maximum_since=None):
    """``(words, period)`` of a field at one valid time: what it is, and the time its values belong to."""
    from datetime import timedelta
    words, when = FIELD_WORDS.get(field, (field.replace("_", " "), None))
    if when == "now":
        return words, f"at {valid_time}"
    if when == "interval":
        return f"largest {words}", f"from {maximum_since or 'the last start of the running maximum'} to {valid_time}"
    if when == "start":
        return words, f"from {totals_since or 'the start of the run'} to {valid_time}"
    if when is None:
        return words, None
    moment = _valid_moment(valid_time)
    begin = f"{when} h earlier" if moment is None else (moment[0] - timedelta(hours=when)).strftime(moment[1])
    return f"{when} h {words}", f"from {begin} to {valid_time}"


def write_product_frame(path, products, *, valid_time, latitude, longitude,
                        global_attrs=None):
    """Write aggregate fields through the Rust classic NetCDF emitter.

    Only requested products leave the device. This does not manufacture
    member wrfouts for rendering. Latitude/longitude are already prepared
    host static fields. Renderer support for this schema is a separate door.

    Every variable says what it is and which time it belongs to
    (``long_name``, ``valid_period``) and names its coordinates; the limits
    and fields this hour leaves out (``products.left_out``, the rows of
    :func:`frame_requests`) are listed with the reason.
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
            getattr(products, "member_order", range(products.members)),
            getattr(products, "applied_weights", getattr(products, "member_weights", None))), sort_keys=True))
        writer.setncattr("probability_scale", "fraction")
        totals_since = dict(global_attrs or {}).get("totals_since")
        # When each running maximum began, where the run records it (a JSON object, field to time stamp).
        maxima_since = dict(global_attrs or {}).get("maxima_since")
        maxima_since = json.loads(maxima_since) if isinstance(maxima_since, str) else {}
        if totals_since is not None:
            writer.setncattr("forecast_start", str(totals_since))
        spacing = _spacing_near_centre(coordinates["XLAT"], coordinates["XLONG"])
        if spacing is not None:
            writer.setncattr("grid_spacing_m", spacing)
        left_out = tuple(getattr(products, "left_out", ()) or ())
        if left_out:
            writer.setncattr("ensemble_left_out", json.dumps(list(left_out), sort_keys=True))
        for name, values in coordinates.items():
            variable = writer.createVariable(name, "float32", ("south_north", "west_east"))
            word, unit = (("latitude", "degrees_north") if name == "XLAT" else ("longitude", "degrees_east"))
            variable.units, variable.standard_name, variable.long_name = unit, word, f"{word} of the grid point"
            variable[:] = values

        def describe(variable, field, kind, *, gridded=True):
            words, period = field_description(field, valid_time, totals_since, maxima_since.get(field))
            floor = counted_from(field)
            counted = (f" (values below {floor:g} count as {floor:g})"
                       if np.isfinite(floor) and kind.startswith(("ensemble mean", "ensemble spread", "probability-matched",
                                                                  "localized")) else "")
            variable.long_name = f"{kind}{counted}: {words}" + ("" if period is None else f", {period}")
            if period is not None:
                variable.valid_period = period
            if gridded:
                variable.coordinates = "XLAT XLONG"

        kinds = {"mean": "ensemble mean", "spread": "ensemble spread (sample standard deviation)",
                 "min": "smallest member", "max": "largest member", "finite_count": "number of members with a value",
                 "pmm": "probability-matched mean"}
        for request in products.requests:
            field = request.field
            limits = f"each limit in {field}_thresholds"
            event = f"{_COMPARISON_WORDS[request.comparison]} {limits}"
            for kind in ("mean", "spread", "min", "max", "finite_count",
                         *(("pmm",) if f"{field}:pmm" in products.outputs else ())):
                name = f"{field}_{kind}"
                array = products.outputs[f"{field}:{kind}"]
                variable = writer.createVariable(name, array.dtype, ("south_north", "west_east"))
                variable.units = "members" if kind == "finite_count" else request.units
                variable.ensemble_product = kind
                describe(variable, field, kinds[kind])
                variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
            if request.thresholds:
                threshold_dim = f"{field}_threshold"
                writer.createDimension(threshold_dim, len(request.thresholds))
                variable = writer.createVariable(f"{field}_thresholds", "float32", (threshold_dim,))
                variable.units = request.units
                describe(variable, field, "limits of the chances", gridded=False)
                dropped = [row for row in left_out if row.get("field") == field and row.get("thresholds")]
                if dropped:
                    variable.not_reached = np.asarray([v for row in dropped for v in row["thresholds"]], np.float32)
                    variable.not_reached_reason = "; ".join(dict.fromkeys(str(row["reason"]) for row in dropped))
                variable[:] = np.asarray(request.thresholds, np.float32)
                variable = writer.createVariable(f"{field}_probability", "float32", (threshold_dim, "south_north", "west_east"))
                variable.units = "1"
                variable.comparison = request.comparison
                describe(variable, field, f"share of the members {event}")
                array = products.outputs[f"{field}:probability"]
                variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
                if request.paintball:
                    words_dim = f"{field}_member_word"
                    writer.createDimension(words_dim, (products.members + 63) // 64)
                    variable = writer.createVariable(f"{field}_paintball", "uint64", (threshold_dim, words_dim, "south_north", "west_east"))
                    variable.bit_order = "word * 64 + least-significant-bit index is member index"
                    describe(variable, field, f"which members are {event}, one bit a member")
                    array = products.outputs[f"{field}:paintball"]
                    variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
                if f"{field}:nmep" in products.outputs:
                    radius_dim = f"{field}_nmep_radius"
                    writer.createDimension(radius_dim, len(request.nmep_km))
                    variable = writer.createVariable(f"{field}_nmep_radius_km", "float32", (radius_dim,))
                    variable.units = "km"
                    variable.long_name = f"radii of {field}_nmep"
                    variable[:] = np.asarray(request.nmep_km, np.float32)
                    variable = writer.createVariable(f"{field}_nmep", "float32",
                                                     (radius_dim, threshold_dim, "south_north", "west_east"))
                    variable.units = "1"
                    variable.comparison = request.comparison
                    variable.ensemble_product = "nmep"
                    describe(variable, field, f"share of the members {event} somewhere within each radius in "
                                              f"{field}_nmep_radius_km")
                    variable.neighbourhood_contract = NEIGHBOURHOOD_CONTRACT
                    variable.grid_spacing_m = request.grid_spacing_m
                    array = products.outputs[f"{field}:nmep"]
                    variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
                if request.spaghetti:
                    member_dim, row_dim, col_dim = f"{field}_member", f"{field}_cell_y", f"{field}_cell_x"
                    for dim, size in ((member_dim, products.members), (row_dim, shape[0] - 1), (col_dim, shape[1] - 1)):
                        writer.createDimension(dim, size)
                    variable = writer.createVariable(f"{field}_spaghetti", "uint8", (threshold_dim, member_dim, row_dim, col_dim))
                    variable.corner_order = _corner_words(coordinates["XLAT"], coordinates["XLONG"])
                    # A grid square between four points, not a point: it has no XLAT/XLONG of its own.
                    describe(variable, field, f"which corners of each grid square are {event}, one member after another",
                             gridded=False)
                    array = products.outputs[f"{field}:spaghetti"]
                    variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
            if f"{field}:lpmm" in products.outputs:
                variable = writer.createVariable(f"{field}_lpmm", "float32", ("south_north", "west_east"))
                variable.units = request.units
                variable.ensemble_product = "lpmm"
                describe(variable, field, "localized probability-matched mean")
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
                # The renderer draws stamps from the first and only the members' lines from the second.
                variable.ensemble_product = ("spaghetti_source" if field in getattr(products, "lines_only", ())
                                             else "postage_stamp_source")
                describe(variable, field, "the members one by one")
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
            variable.long_name = f"levels of {field}_percentile"
            variable[:] = levels
            variable = writer.createVariable(f"{field}_percentile", "float32",
                                             (level_dim, "south_north", "west_east"))
            variable.units = request.units
            variable.ensemble_product = "percentile"
            describe(variable, field, "ensemble percentile")
            variable.percentile_method = ("numpy linear (Hyndman-Fan type 7) across members; unequal member "
                                          "weights: Akinshin weighted type 7 (arXiv 2304.07265)")
            array = products.outputs[f"{field}:percentile"]
            variable[:] = xp.asnumpy(array) if hasattr(xp, "asnumpy") else np.asarray(array)
    return path


def _spacing_near_centre(latitude, longitude):
    """The grid spacing in metres from the coordinates' middle 64 x 64 points; None where the two directions differ."""
    from woof.ensemble.pool import lattice_spacing_m
    middle = tuple(slice(max(0, n // 2 - 32), n // 2 + 32) for n in latitude.shape)
    try:
        spacing = lattice_spacing_m(latitude[middle], longitude[middle])
    except ValueError:
        return None
    return round(spacing, 1) if np.isfinite(spacing) else None


def _corner_words(latitude, longitude):
    """Which corner of a grid square each bit of a spaghetti code is, by index and by compass."""
    south_first = bool(np.nanmean(latitude[-1]) >= np.nanmean(latitude[0]))
    east_last = bool(np.nanmean(np.sin(np.radians(longitude[:, -1] - longitude[:, 0]))) >= 0)
    near, far = ("south", "north") if south_first else ("north", "south")
    left, right = ("west", "east") if east_last else ("east", "west")
    return (f"bits 0,1,2,3: {near}-{left} (y,x), {near}-{right} (y,x+1), {far}-{right} (y+1,x+1), "
            f"{far}-{left} (y+1,x); 255 missing")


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
        numbers = _stamp_order_numbers([{}] * count, getattr(products, "member_order", None))
        # "Member N" with N the member's place is what a stamp without a label says already.
        return ([f"Member {n}" for n in numbers] if numbers != list(range(1, count + 1)) else None), None
    rows = [row if isinstance(row, dict) else {} for row in metadata]
    numbers = _stamp_order_numbers(rows, getattr(products, "member_order", None))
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


def _stamp_order_numbers(rows, member_order=None):
    """Each member's number from 1 as the run's order counts it: the ladder variant its physics arm names (m0003-base is
    the order's member 4), else its ``member_id`` + 1, else its place in this roster. Breakages this prevents: an
    ensemble that went on without the members whose start could not be built runs the kept members as a roster of
    their own, numbered from 0, and its stamps called the order's member 4 "Member 2"; maps drawn from members 6 to 10
    while the rest still ran called them "Member 1" to "Member 5"."""
    def places():
        order = [row.get("member_id") for row in rows]
        if not all(type(member) is int for member in order) and member_order is not None:
            order = list(member_order)
        distinct = (len(order) == len(rows) and len(set(order)) == len(order)
                    and all(isinstance(member, (int, np.integer)) and not isinstance(member, bool) and member >= 0
                            for member in order))
        return [int(member) + 1 for member in order] if distinct else list(range(1, len(rows) + 1))

    numbers = []
    for row in rows:
        recipe = row.get("perturbation_recipe") if isinstance(row.get("perturbation_recipe"), dict) else {}
        arm = row.get("physics_arm", recipe.get("physics_arm"))
        found = _STAMP_VARIANT_MEMBER.match(arm) if isinstance(arm, str) else None
        if found is None:
            return places()
        numbers.append(int(found.group(1)) + 1)
    return numbers if len(set(numbers)) == len(numbers) else places()


# --- Names of 3.0.19, kept for programs that import them ---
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

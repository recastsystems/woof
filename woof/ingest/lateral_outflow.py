"""The edges of a specified domain in the fast numerics: what leaves is the model's own air.

WRF's specified zone holds the forcing frames' temperature, moisture, mass and wind on every side.  Where the
wind enters, that is the forcing.  Where it leaves, the frame can only repeat what the model has just sent
there, and it is another model's version of it: usually colder in the lowest kilometres.  The held strip is then
a dense column with a step in temperature and surface pressure against the free rows, and it does what a cold
pool does: it sinks, spreads inward under the outgoing air and lifts it on the first row the relaxation does not
touch.  In moist air that row rains, along the whole side.

``lbc_outflow = "model"`` (the default) serves each step tables in which

* theta and vapour are the frame plus ``w`` times the departure of the first free row from the frame there, in
  the lower part of the column (``REACH_ETA``).  ``w`` is 1 where the wind leaves or stands still,
  the frame's and the model's both, and 0 where either enters at 3 m/s or more (``RAMP_M_S``);
* that departure belongs to one height above the sea, so less of it is taken where the ground steps between the
  forced cell and the first free row, and none from about 350 m (``STEP_PA``).  A valley's cold pool set on the
  ridge beside it drains back into the valley and is copied again, colder;
* the result stays within 1 K and 1.5 g/kg of the frame's value there and the model's on the first free row.  Where the
  frame had a cold spot on that row alone, the departure made the edge 7 K warmer than the frame and the model both;
* column mass and geopotential are the frame's, moved so that this column stands hydrostatically under the
  frame's geopotential at the lid: no pressure step is left at the strip;
* cloud, rain and the other mass-coupled scalars leave with the first free row's values;
* where two sides meet, each wind follows the side it crosses and passes to the other side's rule over the width of
  the zone, so that an outflow does not stop one row short of the corner;
* the wind is the frame's, and on every side its lowest layer (``SHAPE_ETA``) is multiplied by a factor that
  spreads the frame's own layer-mean speed over the layer as the model spreads its speed three zone widths in
  (``SHAPE_DEPTH``), beyond the edge's own wind.
  A source on pressure levels has nothing between its 10 m wind and its lowest level above ground, so its frames
  draw a straight line there while the model's boundary layer is mixed: a calm border on the 10 m wind map, and a
  faster stripe inside it.  The factor stays between 1/2 and 2, so the edge's wind is always the forcing's.

The tables are a pure function of the frames and the step's start state, evaluated once a step, so nothing of them
is in a checkpoint.  ``lbc_outflow = "forcing"`` keeps WRF's zone, and so do strict numerics, the strict WRF
process, nests, digital filter starts, and a zone relaxed on a time scale of its own (``woof downscale --point``).
The regional adjoint differentiates the rule (``woof/ad/regional/families/lbc_outflow``).
"""
from __future__ import annotations

from types import MappingProxyType

import numpy as np

from woof.core.ad_seams import seam

_THREADS = 256
_SIDES = ("west", "east", "south", "north")
_ENDS = {"west": ("south", "north"), "east": ("south", "north"),
         "south": ("west", "east"), "north": ("west", "east")}
_SLOT = "lbc_outflow_tables"
_WEIGHT_SLOT, _SHAPE_SLOT = "lbc_outflow_weight", "lbc_outflow_shape"

#: Outward wind (m/s), the lesser of the frame's and the model's, at which the weight leaves 0 and reaches 1.
RAMP_M_S = (-3.0, 0.0)
#: Step of the ground between a forced cell and the first free row, in Pa of base column mass (11 to a metre), up
#: to which the whole departure is taken, and from which none is.
STEP_PA = (1000.0, 4000.0)
#: Eta above which theta and vapour are the frame's, and below which they take the whole departure.
REACH_ETA = (0.55, 0.75)
#: The same for the shape of the wind profile, the bounds of its factor (1/2 to 2) and the wind (m/s) too light
#: to have a profile.
SHAPE_ETA = (0.80, 0.88)
SHAPE_LIMIT, CALM_M_S = 2.0, 0.5
#: Cells in from the edge (three zone widths) where the model's wind profile is read.  On the first free row it is the
#: edge's own wind come back: on a night with ECMWF edges the factor fed on itself, and the 10 m wind of the outer
#: cells ran 1 to 2 m/s over both the forcing's and HRRR's analysis (Oklahoma, 16 Dec 2026).
SHAPE_DEPTH = 3
#: Rise of theta (K) from the lowest level of the first free row to the first level above eta ``STABLE_ETA`` (about
#: 450 m) at which the model's normal wind starts to be let out where it sends more air out than the frame's, and at
#: which it is wholly.  A source on pressure levels has no night jet in its lowest layer: an edge that held the model's
#: back piled its air into a ridge of surface pressure that turned and slowed the wind 3 to 15 cells in (Oklahoma, 16 Dec
#: 2026, north side: the 10 m wind half of both ECMWF's and HRRR's, the 2 m air 0.6 C colder than HRRR's).  A mixed layer
#: by day keeps the frame's: there the model's wind let out sped the whole flow up by 1 m/s (Iowa, 28 Jul 2026).
STABLE_ETA, STABLE_K = 0.95, (2.0, 4.0)

#: The kernels' pointer parameters, in their order.
POINTERS = {
    "edge_outflow_weight": "u v u_v u_t v_v v_t mu_v mu_t mub2d msfu msfv c1h c2h weight",
    "edge_outflow_columns": ("weight th_v th_t ph_v ph_t mu_v mu_t qv_v qv_t "
                             "th_ov th_ot ph_ov ph_ot mu_ov mu_ot qv_ov qv_ot "
                             "mub2d mup thb thp php qv c1h c2h c1f c2f dnw"),
    "edge_wind_shape": "u v u_v u_t v_v v_t mu_v mu_t mub2d msfu msfv c1h c2h dnw shape",
    "edge_outflow_wind": ("shape value tendency mu_v mu_t mu_new out_v out_t mub2d mup wind msf c1h c2h weight dnw "
                          "thb thp"),
    "edge_outflow_corner": "xu_v xu_t yu_v yu_t yv_v yv_t xv_v xv_t",
    "edge_outflow_scalar": "weight value tendency mu_v mu_t mu_new out_v out_t mub2d mup field c1h c2h",
}


def _root(cfg) -> bool:
    return bool(getattr(cfg, "specified", False) and not getattr(cfg, "nested", False)
                and getattr(cfg, "lbc_outflow", "model") == "model"
                # A zone relaxed on a time scale of its own (woof downscale --point) is built for its parent.
                and not getattr(cfg, "relax_timescale_s", 0.0))


def planned(cfg) -> bool:
    """:func:`applies` for a memory plan: it does not fix the process's numerics mode."""
    from woof import numerics, wrf_exact
    return _root(cfg) and not wrf_exact.ENABLED and numerics.peek() != "strict"


def applies(cfg) -> bool:
    """Whether the configuration takes the outflow rule: a specified root in the fast numerics."""
    from woof import numerics, wrf_exact
    return _root(cfg) and not wrf_exact.ENABLED and not numerics.is_strict()


def active(state, cfg) -> bool:
    """Whether this state's served tables take the outflow rule now."""
    if not applies(cfg):
        return False
    if getattr(state, "_host_setup_state", False) or getattr(state, "_dfi_boundary_start", None) is not None:
        return False
    resident = getattr(state, "_lateral_boundary_device", None)
    if resident is None or resident.clock is None or resident.rolling or resident.outflow_served:
        return False
    from woof.ingest.lateral_bc import _relax_side_mask
    return bool(_relax_side_mask(state.lateral_boundaries))        # 0: a tile that touches no edge of the domain


def new_step(state) -> None:
    """Forget the last step's served tables: the step that starts evaluates its own.

    Called with the first tendency of every step.  The key alone would hold a table across a state that was
    replaced under one clock (a tile buffer on its next tile, a restored checkpoint).  Inside the RK3 graph's
    recording the step's tables were evaluated just before it (``serve_step``), and stay.
    """
    resident = getattr(state, "_lateral_boundary_device", None)
    if resident is None or resident.outflow_key is None:
        return
    import sys
    graph = sys.modules.get("woof.core.rk3_graph")
    if graph is None or not graph._CTX.active:
        resident.outflow_key = None


def serve_step(state, cfg):
    """Evaluate and return the step's served tables outside the step (the RK3 graph's front)."""
    from woof.ingest import lateral_bc
    new_step(state)
    return lateral_bc._active_device_interval(state, cfg)[0]


def shape_values(cfg) -> int:
    """How many reals one side's wind shape takes: the longer side's levels and columns."""
    return int(cfg.nz)*max(int(cfg.ny), int(cfg.nx))


def weight_values(cfg) -> int:
    """How many reals one side's weights take: its own, and in the corner squares the other side's."""
    return 2*shape_values(cfg)


def storage_shapes(cfg, values) -> dict:
    """The device storage the served tables add, before allocation (``values``: one interval's reals)."""
    if values <= 0 or not planned(cfg):
        return {}
    return {_SLOT: (int(values),), _WEIGHT_SLOT: (weight_values(cfg),), _SHAPE_SLOT: (shape_values(cfg),)}


def table_values(interval) -> int:
    """How many reals the served tables of ``interval`` hold."""
    return sum(getattr(getattr(field, side), item).size for field in interval.fields.values()
               for side in _SIDES for item in ("value", "tendency"))


@seam("lateral_outflow.hold_frame")
def hold_frame(value, tendency, t, out, out_t) -> None:
    """The frame's own words at the step's time."""
    out[...] = value + t*tendency
    out_t[...] = tendency


def serve(state, cfg, interval, dtbc, key):
    """The tables of ``interval`` at ``dtbc`` with the outflow rule, evaluated once per step."""
    from woof.ingest import lateral_bc
    resident = state._lateral_boundary_device
    if resident.outflow_key == key:
        return resident.outflow_interval
    fields = resident.outflow_fields
    if fields is None or tuple(fields) != tuple(interval.fields):      # a series may gain or lose a species
        size = max(table_values(interval), *map(table_values, resident.intervals))
        packed = lateral_bc._lbc_scratch(state, (size,), _SLOT)
        if _SLOT not in resident.scratch_slots:
            resident.scratch_slots.update((_SLOT, _WEIGHT_SLOT, _SHAPE_SLOT))
            resident.device_nbytes += int(packed.nbytes)
        fields, offset = {}, 0
        for name, field in interval.fields.items():
            sides = {}
            for side in _SIDES:
                shape = getattr(field, side).value.shape
                size = int(np.prod(shape))
                sides[side] = lateral_bc._DeviceSideBoundary(
                    packed[offset:offset + size].reshape(shape),
                    packed[offset + size:offset + 2*size].reshape(shape))
                offset += 2*size
            fields[name] = lateral_bc._DeviceFieldBoundary(**sides)
        resident.outflow_fields = fields
        resident.outflow_interval = lateral_bc._DeviceBoundaryInterval(MappingProxyType(fields))

    def pair(tables, name, side):
        side_table = getattr(tables[name], side)
        return side_table.value, side_table.tendency

    from woof.core.kernels import get_kernel

    def launch(entry, pointers, scalars, count):
        get_kernel("lbc_outflow", entry)(((count + _THREADS - 1)//_THREADS,), (_THREADS,), (*pointers, *scalars))

    evaluate(state, cfg, names=tuple(interval.fields),
             table=lambda name, side: pair(interval.fields, name, side),
             served=lambda name, side: pair(fields, name, side),
             weights=lateral_bc._lbc_scratch(state, (weight_values(cfg),), _WEIGHT_SLOT),
             shape=lateral_bc._lbc_scratch(state, (shape_values(cfg),), _SHAPE_SLOT),
             width=int(interval.fields["mu"].west.value.shape[-1]), dtbc=dtbc,
             seams=lateral_bc._relax_side_mask(state.lateral_boundaries),
             thb_3d=state.thb.ndim == 3, launch=launch)
    resident.outflow_key = key
    return resident.outflow_interval


def evaluate(state, cfg, *, names, table, served, weights, shape, width, dtbc, seams, thb_3d, launch) -> None:
    """Write the served tables of one step from the frames and the step's start state.

    ``table(name, side)`` and ``served(name, side)`` give a side's (value, tendency) arrays,
    ``launch(entry, pointers, scalars, count)`` runs one kernel over ``count`` threads: a single run and a
    packed member batch differ in those three only.
    """
    from woof.core import constants as c
    from woof.ingest import lateral_bc

    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    i4, f4 = np.int32, np.float32
    zone = int(cfg.spec_zone)
    donor = min(max(zone, int(cfg.relax_zone)), width - 1)
    t, dt = f4(dtbc), f4(lateral_bc.lateral_boundary_clock_dt(cfg))
    owns = {name: bool(seams & bit) for name, bit in lateral_bc._RELAX_SIDE_BITS}
    moist = "qv" in names and state.qv is not None
    grid = (i4(nz), i4(ny), i4(nx))

    def hold(name, side):
        (value, tendency), (out, out_t) = table(name, side), served(name, side)
        hold_frame(value, tendency, t, out, out_t)

    for code, side in enumerate(_SIDES):
        if not owns[side]:
            for name in names:
                hold(name, side)
            continue
        along = ny if code < 2 else nx
        corners = i4(int(owns[_ENDS[side][0]]) + 2*int(owns[_ENDS[side][1]]))
        mu = table("mu", side)
        mass = (*mu, served("mu", side)[0])
        launch("edge_outflow_weight",
               (state.u, state.v, *table("u", side), *table("v", side), *mu, state.mub2d,
                state.msfu, state.msfv, state.c1h, state.c2h, weights),
               (*map(f4, RAMP_M_S), t, i4(state.has_msf), i4(code),
                i4(donor), corners, i4(along), i4(width), *grid),
               nz*along)
        # A dry run passes the mass tables where vapour's would be; the kernel reads neither.
        vapour = "qv" if moist else "mu"
        launch("edge_outflow_columns",
               (weights, *table("theta", side), *table("phi", side), *mu, *table(vapour, side),
                *served("theta", side), *served("phi", side), *served("mu", side), *served(vapour, side),
                state.mub2d, state.mup, state.thb, state.thp, state.php, state.qv if moist else state.thp,
                state.c1h, state.c2h, state.c1f, state.c2f, state.dnw),
               (f4(state.p_top), f4(c.RD/c.P0), f4(1.0/c.P0), f4(c.CV/c.CP), f4(c.RVOVRD),
                *map(f4, REACH_ETA), *map(f4, STEP_PA),
                t, dt, i4(moist), i4(thb_3d), i4(getattr(cfg, "use_theta_m", 0) or 0),
                i4(code), i4(donor), i4(zone), corners, i4(along), i4(width), *grid),
               along*width)
        deep = max(donor, min(SHAPE_DEPTH*width, (nx if code < 2 else ny)//2 - 1))
        launch("edge_wind_shape",
               (state.u, state.v, *table("u", side), *table("v", side), *mu, state.mub2d,
                state.msfu, state.msfv, state.c1h, state.c2h, state.dnw, shape),
               (*map(f4, SHAPE_ETA), f4(SHAPE_LIMIT), f4(CALM_M_S), t, i4(state.has_msf),
                i4(code), i4(donor), i4(deep), corners, i4(along), i4(width), *grid),
               nz*along)
        for kind, name in enumerate(("u", "v")):
            length = along + int((kind == 0) != (code < 2))
            launch("edge_outflow_wind",
                   (shape, *table(name, side), *mass, *served(name, side), state.mub2d, state.mup,
                    getattr(state, name), state.msfu if kind == 0 else state.msfv, state.c1h, state.c2h,
                    weights, state.dnw, state.thb, state.thp),
                   (t, dt, *map(f4, REACH_ETA), f4(STABLE_ETA), *map(f4, STABLE_K), i4(state.has_msf), i4(thb_3d),
                    i4(kind), i4(code), i4(donor), i4(zone), corners, i4(length), i4(along), i4(width), *grid),
                   nz*length*width)
        for name in names:
            if name in ("u", "v", "theta", "phi", "mu") or (name == "qv" and moist):
                continue
            field = getattr(state, name, None)
            if field is None or name == "w" or lateral_bc._is_chem_field(name):
                hold(name, side)        # chemistry has its own flow rule
                continue
            launch("edge_outflow_scalar",
                   (weights, *table(name, side), *mass, *served(name, side), state.mub2d, state.mup, field,
                    state.c1h, state.c2h),
                   (t, dt, i4(code), i4(donor), i4(zone), corners, i4(along), i4(width), *grid),
                   nz*along*width)

    for x in ("west", "east"):
        for y in ("south", "north"):
            if owns[x] and owns[y]:
                launch("edge_outflow_corner",
                       (*served("u", x), *served("u", y), *served("v", y), *served("v", x)),
                       (dt, i4(x == "east"), i4(y == "north"), i4(donor), i4(zone), i4(width), *grid),
                       2*nz*width*width)


__all__ = ["POINTERS", "RAMP_M_S", "REACH_ETA", "SHAPE_ETA", "STABLE_ETA", "STABLE_K", "active", "applies", "evaluate", "planned", "serve",
           "shape_values", "storage_shapes", "table_values", "weight_values"]

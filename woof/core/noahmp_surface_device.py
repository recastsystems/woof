"""Device-resident Noah-MP surface classification and parameter selection.

The launch capacity is the grid size, never a device count. Each current land
cell owns its original row. Inactive rows borrow the first active column for
safe intermediate arithmetic and never scatter. Thus an in-place land/ice or
category change takes effect on the next call without a host decision.

A driver whose four identity fields have no step-loop writer
(``params.static_surface_identity``, set by initialize_physics) takes the
compacted layout instead (:func:`_compact_layout`): the slab runs over the
land columns only, built once, and the glacier unit is skipped when no
glacier column exists.  Every land column is the same column arithmetic
either way (tests/test_noahmp_surface_device.py, launch capacity cannot change
a carrier word); only the ocean, sea-ice and glacier rows that never scatter
are dropped.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

# Pinned MPTABLE USGS/MODIS NVEG=27/20, SOILPARM STAS=19.
# Price the complete rectangle, including categories the native routine skips.
MAX_VEGETATION_CLASSES = 27
MAX_SOIL_CLASSES = 19


def device_route(cfg):
    """Whether ``cfg``'s Noah-MP steps on the resident route: always, from
    2.9.14 (noahmp_runtime.NoahmpRuntimeParameters.uses_device_surface_layout).
    Pricing follows the route; :func:`selected_options` still says whether a
    non-default option is selected (nest feedback reads that)."""
    return int(getattr(cfg, "sf_surface_physics", 4)) == 4


def selected_options(cfg):
    return int(getattr(cfg,"noahmp_output",1))==3 or float(getattr(cfg,"soiltstep",0.0)) > 0 or any(int(getattr(cfg, name, default)) != default
               for name, default in (("opt_gla",1), ("opt_alb", 2), ("opt_stc", 1),
                                     ("opt_rsf", 1), ("opt_btr", 1), ("opt_snf", 1),
                                     ("dveg", 4), ("opt_inf", 1), ("opt_run", 3),
                                     ("opt_rad", 3), ("opt_frz", 1), ("opt_tbot", 2), ("opt_crs", 1), ("opt_sfc", 1), ("opt_soil", 1), ("opt_tdrn",0),("opt_irr",0),("opt_irrm",0),("opt_crop",0),("opt_runsub",0),("opt_tksno",1),
                                     # Zhang (2022) wetland: its store and maps ride the device surface.
                                     ("noahmp_wetland",0)))


def parameter_bytes_per_row(cfg):
    from woof.core.noahmp_column_slab import PARAMETER_INTS, slab_parameter_widths
    return 4 * (sum(slab_parameter_widths(opt_alb=cfg.opt_alb,
                                         opt_rsf=cfg.opt_rsf, opt_run=cfg.opt_run, opt_rad=cfg.opt_rad, opt_crs=cfg.opt_crs, opt_sfc=cfg.opt_sfc,dveg=cfg.dveg,opt_tdrn=cfg.opt_tdrn,opt_irr=cfg.opt_irr,opt_crop=cfg.opt_crop,opt_runsub=int(getattr(cfg,"opt_runsub",0))).values())
                + len(PARAMETER_INTS))


_MASK = ContextVar("noahmp_surface_mask", default=None)


@contextmanager
def active_columns(mask):
    token = _MASK.set(mask)
    try:
        yield
    finally:
        _MASK.reset(token)


def column_mask():
    return _MASK.get()


def active_probe(flag):
    mask = _MASK.get()
    return flag if mask is None else flag & mask


def parameter_pool(params, nsoil):
    """Upload the finite table identity space once, before model stepping.

    Uses the existing pinned TRANSFER_MP_PARAMETERS for table setup. Runtime
    selection, including changes to either category grid, is a device gather.
    Soil 14's unassigned FRZX is never invented: an active such row is refused.
    """
    import cupy as cp
    from woof.core.noahmp import SOILPARM_SECTION
    from woof.core.noahmp_column_slab import parameter_fields

    # A host shim (tools/health_field_census.py runs initialize_physics on
    # NumPy) has no device to name; one pool per process serves it.
    get_device = getattr(getattr(getattr(cp, "cuda", None), "runtime", None), "getDevice", None)
    key = (get_device() if get_device is not None else 0, int(nsoil),
           params.land_options["opt_alb"], params.land_options["opt_rsf"],
           params.land_options.get("opt_run", 3), params.land_options.get("opt_rad", 3), params.land_options.get("opt_crs", 1), params.land_options.get("opt_sfc", 1),params.land_options.get("opt_soil",1),params.land_options.get("dveg",4),params.land_options.get("opt_tdrn",0),params.land_options.get("opt_irr",0),params.land_options.get("opt_crop",0),
           params.land_options.get("opt_runsub",0))
    pools = params.__dict__.setdefault("_device_parameter_pools", {})
    if key in pools:
        return pools[key]
    ns = len(params.bundle.soil[SOILPARM_SECTION].rows)
    nv = params.n_vegetation_classes
    if nv > MAX_VEGETATION_CLASSES or ns > MAX_SOIL_CLASSES:
        raise ValueError("Noah-MP parameter tables exceed their admission bound")
    depth_soils=params.land_options.get("opt_soil",1)==2
    rows = [params.slab_row(vegtyp=v, soiltyp=((7,14,14,14) if s==14 else (s,) * nsoil),
                           slopetype=1, soilcolor=4, nsoil=nsoil)
            for v in range(1, nv + 1) for s in range(1, ns + 1)
            if (s != 14 or depth_soils) and params._veg.values["NROOT"][v-1] > 0]
    lookup = np.full((nv + 1, ns + 1), -1, dtype=np.int64)
    index = 0
    for v in range(1, nv + 1):
        for s in range(1, ns + 1):
            if (s != 14 or depth_soils) and params._veg.values["NROOT"][v-1] > 0:
                lookup[v, s] = index
                index += 1
    pool = parameter_fields(rows, np.arange(len(rows), dtype=np.int32),
                            opt_alb=key[2], opt_rsf=key[3], opt_run=key[4], opt_rad=key[5], opt_crs=key[6], opt_sfc=key[7],dveg=key[9],opt_tdrn=key[10],opt_irr=key[11],opt_crop=key[12],opt_runsub=key[13])
    pools[key] = (pool, cp.asarray(lookup), nv, ns)
    return pools[key]


_CLASSIFIERS = {}


def _classify(params, fields, lookup, nv, ns, urban_on):
    """One launch for the current masks and native urban/soil remapping."""
    import cupy as cp
    identity = params.land_use
    key = (identity.isice, identity.isurban, identity.natural,
           tuple(identity.lcz), nv, ns, bool(urban_on))
    kernel = _CLASSIFIERS.get(key)
    if kernel is None:
        urban_test = " || ".join(f"rawveg == {int(v)}" for v in
                                  (identity.isurban, *identity.lcz))
        mapped_urban = identity.natural if urban_on else identity.isurban
        body = f"""
        urban = {urban_test};
        veg = urban ? {int(mapped_urban)} : (int)rawveg;
        soil = rawsoil == 14 && xice == 0.0f ? 7 : (int)rawsoil;
        sea_ice = xice >= threshold;
        water = (xland - 1.5f >= 0.0f) && !sea_ice;
        const bool land = !(sea_ice || water);
        glacier = land && veg == {int(identity.isice)};
        active = land && !glacier;
        const int cv = min(max(veg,1),{nv});
        const int cs = min(max(soil,1),{ns});
        mapped = lookup[cv * {ns+1} + cs];
        invalid = active && (veg < 1 || veg > {nv} || soil < 1 ||
                             soil > {ns} || mapped < 0);
        """
        kernel = cp.ElementwiseKernel(
            "float32 xland, float32 xice, V rawveg, S rawsoil, "
            "raw int64 lookup, float32 threshold",
            "bool sea_ice, bool water, bool glacier, bool active, "
            "int32 veg, int32 soil, int64 mapped, bool invalid, bool urban",
            body, "noahmp_surface_classify", options=("-std=c++17",))
        _CLASSIFIERS[key] = kernel
    return kernel(fields["xland"], fields["xice"], fields["ivgtyp"],
                  fields["isltyp"], lookup, np.float32(params.xice_threshold))


def layout(params, fields, *, nsoil, sf_urban_physics=0):
    """The device layout this driver steps on: compacted where its surface
    identity is static (:func:`compacts`), the full grid otherwise."""
    if compacts(params):
        return _compact_layout(params, fields, nsoil=nsoil,
                               sf_urban_physics=sf_urban_physics)
    return _dense_layout(params, fields, nsoil=nsoil,
                         sf_urban_physics=sf_urban_physics)


IDENTITY_FIELDS = ("xland", "xice", "ivgtyp", "isltyp")
_COMPACT_CACHE = "_compact_surface_layout"
_IDENTITY_CHECKS = {}


def compacts(params):
    """Whether this driver's layout may be compacted once and reused.

    Only a driver whose identity fields have no step-loop writer
    (``static_surface_identity``: no prognostic ice, no ocean model, no
    sst_update) and whose buffer is not handed between tile footprints
    (``surface_footprints_rotate``, set by tilestream's [tiles] road, where
    one buffer's identity fields are re-gathered for each tile it serves).
    Anything else keeps the full-grid layout, which follows an in-place
    identity change on the next call without a host decision."""
    return (bool(getattr(params, "static_surface_identity", False))
            and not getattr(params, "surface_footprints_rotate", False))


def forget_compact_layout(params):
    """Drop the compacted land list ``params`` built for the footprint it
    last stepped.  tilestream's [tiles] road calls it on every buffer before
    the run binds its tiles: a buffer built with a warm-up step compacted its
    own neutral surface, and a lent buffer compacted another plan's tile, so
    the list names neither this run's land columns.  The next call builds it
    again from the gathered surface (or keeps the full grid, :func:`compacts`).

    BREAKAGE IT PREVENTS: the run's geography walk refused every Noah-MP
    [tiles] run whose buffers held one (GeographyNotGatherable on
    ``_compact_surface_layout``, 3.0.12 to 3.0.15), and a buffer serving one
    tile would keep the stale list until the identity check refused."""
    params.__dict__.pop(_COMPACT_CACHE, None)


def _identity_changed(arrays, copies):
    """One device flag: does any identity word differ from the copy taken
    when the compacted layout was built (bit patterns, so NaN or -0.0 count
    as the words they are)."""
    import cupy as cp

    def words(array):
        return array.view(cp.uint32 if array.dtype.itemsize == 4 else
                          cp.uint64 if array.dtype.itemsize == 8 else cp.uint8)

    operands = [words(value) for pair in zip(arrays, copies) for value in pair]
    key = tuple(operand.dtype.str for operand in operands)
    kernel = _IDENTITY_CHECKS.get(key)
    if kernel is None:
        kernel = cp.ReductionKernel(
            "A x0, A s0, B x1, B s1, C x2, C s2, D x3, D s3", "uint32 y",
            "(unsigned int)((x0 != s0) | (x1 != s1) | (x2 != s2) | (x3 != s3))",
            "a | b", "y = a", "0", "noahmp_surface_identity_changed")
        _IDENTITY_CHECKS[key] = kernel
    return kernel(*operands).reshape(1)


def _compact_layout(params, fields, *, nsoil, sf_urban_physics=0):
    """The land columns only, built from the full-grid layout once.

    Built on the first call (two host reads: the land count and the glacier
    count), then returned as the same arrays on every later call, so a step
    performs no classification and no host read.  ``land_j``/``land_i`` and
    ``gather_j``/``gather_i`` name the active columns in the full layout's
    order, ``row`` is their parameter row and ``active`` is all true; every
    other key is the full layout's.  ``glacier_columns`` is the host count
    the caller uses to skip the glacier unit when it is zero.

    BREAKAGE THE CHECK PREVENTS: a stale list after an identity word changed
    in place would leave a new land column unstepped and keep stepping a
    column that is no longer land.  Each later call compares the four fields
    with the copies taken at the build, on the device, and refuses through
    the step's health ledger, the static-identity refusal of the host layout
    (NoahmpRuntimeParameters.surface_layout).
    """
    import cupy as cp
    from woof.core import health_ledger

    arrays = tuple(fields[name] for name in IDENTITY_FIELDS)
    key = (cp.cuda.runtime.getDevice(), int(nsoil), bool(int(sf_urban_physics)),
           np.float32(params.xice_threshold).tobytes(),
           tuple((int(a.data.ptr), a.shape, a.dtype.str) for a in arrays))
    held = params.__dict__.get(_COMPACT_CACHE)
    if held is not None and held[0] == key:
        _, copies, compact = held
        changed = _identity_changed(arrays, copies)

        def refuse(bits):
            if bits:
                raise RuntimeError(
                    "Noah-MP static surface identity changed after its compacted "
                    "layout was built; rebuild the domain physics for the changed "
                    "footprint")
        ledger = health_ledger.active()
        if ledger is None:
            refuse(int(changed.item()))
        else:
            ledger.record("noahmp.surface.static_identity", changed, refuse)
        return compact
    if cp.cuda.get_current_stream().is_capturing():
        # The build reads two counts to the host; a capture cannot.
        return _dense_layout(params, fields, nsoil=nsoil,
                             sf_urban_physics=sf_urban_physics)
    params.__dict__.pop(_COMPACT_CACHE, None)
    dense = _dense_layout(params, fields, nsoil=nsoil,
                          sf_urban_physics=sf_urban_physics)
    columns = cp.flatnonzero(dense["active"])
    nx = int(dense["glacier"].shape[1])
    land_j = columns // nx
    land_i = columns % nx
    compact = dict(dense)
    compact.update(land_j=land_j, land_i=land_i, gather_j=land_j, gather_i=land_i,
                   active=cp.ones(int(columns.size), dtype=cp.bool_),
                   row=cp.ascontiguousarray(dense["row"][columns]),
                   glacier_columns=int(dense["census"]["glacier"].item()))
    copies = tuple(array.copy() for array in arrays)
    params.__dict__[_COMPACT_CACHE] = (key, copies, compact)
    return compact


def _dense_layout(params, fields, *, nsoil, sf_urban_physics=0):
    import cupy as cp
    from woof.core import health_ledger

    pool, lookup, nv, ns = parameter_pool(params, nsoil)
    sea_ice, water, glacier, active, veg, soil, mapped, invalid, urban = _classify(
        params, fields, lookup, nv, ns, bool(sf_urban_physics))
    flags = (invalid.any().astype(cp.uint32)
             | ((glacier.any() & (not params.glacier_path)).astype(cp.uint32) << 1)).reshape(1)

    def refuse(bits):
        if bits & 1:
            raise ValueError("Noah-MP active column has an out-of-table category "
                             "or a native-unassigned parameter row")
        if bits & 2:
            from woof.core.noahmp_runtime import NoahmpGlacierColumnError
            raise NoahmpGlacierColumnError(
                "Noah-MP glacier path is disabled (glacier_path=False); "
                "the land solver cannot substitute for it")

    ledger = health_ledger.active()
    if ledger is None:
        refuse(int(flags.item()))
    else:
        ledger.record("noahmp.surface.device_identity", flags, refuse)
    n = int(active.size)
    linear = cp.arange(n, dtype=cp.int64)
    first = active.reshape(-1).argmax().astype(cp.int64)
    gather = cp.where(active.reshape(-1), linear, first)
    nx = int(active.shape[1])
    gather_j, gather_i = gather // nx, gather % nx
    row = cp.maximum(mapped, 0).reshape(-1)
    row = row[gather]
    return dict(sea_ice=sea_ice, glacier=glacier, vegtyp=veg, soiltyp=soil, urban=urban,
                land_j=linear // nx, land_i=linear % nx,
                gather_j=gather_j, gather_i=gather_i, active=active.reshape(-1),
                pool=pool, row=row,
                census=dict(land=active.sum(), water=water.sum(),
                            sea_ice=sea_ice.sum(), glacier=glacier.sum()))

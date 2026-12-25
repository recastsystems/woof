"""WRF v4.6.1 CLM lake column driver on CUDA.

The complete WRF lake module is translated to one CUDA thread per lake
column. WRF uses double precision inside the lake model and single precision
for its persistent grid arrays; this driver preserves that boundary. The
ordinary land-surface scheme still runs first, as in WRF's surface driver.
Only cells in the explicit lake mask are gathered and updated here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from woof.numerics import strict_promised
from woof.wrf_exact import ENABLED as WRF_EXACT
from woof.core.lake_schema import (
    LAKE_DEFAULT_DEPTH,
    LAKE_DEFAULT_USE_DEPTH,
    LAKE_FORCING_WORDS,
    LAKE_OUTPUT_LAYOUT,
    LAKE_OUTPUT_WORDS,
    LAKE_STATE_LAYOUT,
    LAKE_STATE_WORDS,
    LAKE_STATIC_LAYOUT,
    LAKE_STATIC_WORDS,
)

#: Snow layers a lake column can hold, the first of the 15 levels of its snow and soil arrays (WRF nlevsnow).
LAKE_SNOW_LAYERS = 5

LAKE_RESTART_FIELDS = ("lake_columns", "lake_static", "lake_latitude")


def _layout_offsets(layout):
    offsets, at = {}, 0
    for name, size in layout:
        offsets[name] = (at, size)
        at += size
    return offsets


#: 2-D history of the lake columns, written only when the lake model runs
#: (a plain run's history inventory is unchanged).  The four upper-case WRF
#: names are WRF's own 2-D lake state; the other three are reductions of
#: WRF's 3-D T_LAKE3D and LAKE_ICEFRAC3D a map can show, with no WRF
#: Registry counterpart.  Without them a frozen lake reads as open water in
#: the history: lakeini hands every lake cell from SEAICE to the lake
#: column (xice = 0), so SEAICE never shows lake ice.  Outside LAKEMASK
#: every field is finite: T_GRND2D, LAKEDEPTH2D, H2OSNO2D and SNOWDP2D hold
#: WRF's own value there, T_LAKE_SFC its declared missing value
#: (:data:`LAKE_MISSING`), and the ice reductions 0.
LAKE_HISTORY = {
    "LAKE_ICEFRAC": ("lake ice fraction of the top lake layer (WRF LAKE_ICEFRAC3D level 1); "
                     "no WRF Registry counterpart", "1"),
    "LAKE_ICE_THICKNESS": ("lake ice thickness: LAKE_ICEFRAC3D times DZ_LAKE3D summed over "
                           "the lake layers; no WRF Registry counterpart", "m"),
    "T_LAKE_SFC": ("lake water temperature of the top lake layer (WRF T_LAKE3D level 1); "
                   "no WRF Registry counterpart", "K"),
    "T_GRND2D": ("lake ground (skin) temperature (WRF T_GRND2D)", "K"),
    "LAKEDEPTH2D": ("lake depth the lake columns run with (WRF LAKEDEPTH2D)", "m"),
    "H2OSNO2D": ("snow water on the lake (WRF H2OSNO2D)", "kg m-2"),
    "SNOWDP2D": ("snow depth on the lake (WRF SNOWDP2D)", "m"),
}
#: The value T_LAKE_SFC carries outside the lakes, declared on the history
#: variable as its ``missing_value`` (NetCDF's default float fill,
#: NC_FILL_FLOAT), so a reader masks it and a map's scale is the lakes' own.
#: The breakage it prevents: these cells were NaN up to 3.0.18 (60,414 of
#: 67,160 cells of a 292 x 230 HRRR-route Ohio frame, every frame), which
#: tripped every finite-value check on the history; 0 K before that
#: stretched every map's scale from 0 to 280 K.
LAKE_MISSING_VALUE = 9.969209968386869e36
#: History fields with a declared missing value, and the value.
LAKE_MISSING = {"T_LAKE_SFC": LAKE_MISSING_VALUE}


def layer_sum(xp, terms):
    """Sum ``terms`` (float32 planes) in one fixed order of float32 additions.

    The order is the one the axis-0 ``cupy.sum(..., dtype=float32)`` that
    computed LAKE_ICE_THICKNESS up to 3.0.14 used: a 512-thread block gives
    each output ``512 // stride`` lanes, ``stride`` being the largest power
    of two not above ``max(32, 512 // layers)``; lane ``k`` adds layers
    ``k, k + lanes, ...`` to 0 in turn, and the lanes then fold in halves.
    Written out so the host frame of a split run (``tilestream.output``)
    adds the same words in the same order as the resident device frame, and
    the two agree to the bit (tests/test_lake_history.py holds this order
    equal to that ``cupy.sum`` on the card).
    """
    n = len(terms)
    stride = 1 << (max(32, 512 // max(n, 1)).bit_length() - 1)
    lanes = 512 // stride
    zero = xp.float32(0)
    acc = [None] * lanes
    for lane in range(min(lanes, n)):
        total = zero + terms[lane]
        for k in range(lane + lanes, n, lanes):
            total = total + terms[k]
        acc[lane] = total
    width = lanes // 2
    while width >= 1:
        for lane in range(width):
            low, high = acc[lane], acc[lane + width]
            if low is None:                 # lower lanes fill first
                continue
            acc[lane] = low + (zero if high is None else high)
        width //= 2
    return acc[0]


def lake_history_fields(fields, xp=None) -> dict:
    """The :data:`LAKE_HISTORY` fields from the persisted lake storage.

    ``xp`` is the array module: cupy (the default) for a resident state's
    device fields, numpy for a split run's host store
    (``tilestream.output.StoreFrame``), which publishes the same bytes.
    """
    if xp is None:
        import cupy as xp

    state = _layout_offsets(LAKE_STATE_LAYOUT)
    static = _layout_offsets(LAKE_STATIC_LAYOUT)
    columns = fields["lake_columns"]
    geometry = fields["lake_static"]
    lake = xp.asarray(fields["lakemask"]) == 1
    zero = xp.float32(0)

    def word(store, offsets, name, level=0):
        return store[offsets[name][0] + level]

    at, size = state["lake_icefrac3d"]
    dz_at, _ = static["dz_lake3d"]
    product = columns[at:at + size] * geometry[dz_at:dz_at + size]
    thickness = layer_sum(xp, [product[k] for k in range(size)])
    values = {
        "LAKE_ICEFRAC": word(columns, state, "lake_icefrac3d"),
        "LAKE_ICE_THICKNESS": thickness,
        "T_LAKE_SFC": word(columns, state, "t_lake3d"),
        "T_GRND2D": word(columns, state, "t_grnd2d"),
        "LAKEDEPTH2D": word(geometry, static, "lakedepth2d"),
        "H2OSNO2D": word(columns, state, "h2osno2d"),
        "SNOWDP2D": word(columns, state, "snowdp2d"),
    }
    # Outside a lake: T_GRND2D, depth and snow are WRF's own arrays, which
    # lakeini and the lake step write only at lake cells (module_sf_lake.F
    # lakeini:5083-5270, lake:397), so elsewhere they keep the value WRF
    # allocates them with and real.exe writes to wrfinput, 0
    # (tools/gen_allocs.c initial_data_value).  T_LAKE_SFC has no WRF
    # counterpart: its declared missing value.  The ice reductions are 0.
    outside = {name: xp.float32(LAKE_MISSING.get(name, 0.0)) for name in values}
    return {name: xp.where(lake, value, outside[name]).astype(xp.float32)
            for name, value in values.items()}

#: 8-byte arena slots one lake column thread holds at most; must equal
#: ``LAKE_ARENA_SLOTS`` in kernels/lake_support.cuh (tests/test_lake_contract.py).
LAKE_ARENA_SLOTS = 1283
#: Columns one lake launch steps at once, and so the arena's width.  The
#: arena replaced a per-thread local frame that CUDA backed for every
#: resident thread of the card (3.3 GiB on an RTX 5090); at this width it
#: holds 0.31 GiB, and a domain with fewer lake columns holds less.
LAKE_LAUNCH_COLUMNS = 32768


def lake_arena_bytes(columns: int) -> int:
    """Device bytes of the arena a lake model with ``columns`` columns holds."""
    return min(max(int(columns), 0), LAKE_LAUNCH_COLUMNS) * LAKE_ARENA_SLOTS * 8


def lake_arena(columns: int, held=None):
    """The arena for ``columns`` lake columns, reusing ``held`` when it fits."""
    import cupy as cp

    size = lake_arena_bytes(columns)
    if held is not None and int(held.nbytes) == size:
        return held
    return cp.empty(max(size, 8), cp.uint8)


def launch_lake_columns(kernel, n: int, args: tuple, arena) -> None:
    """Launch a lake column kernel over ``n`` columns, one arena width at a time.

    ``args`` are the kernel's own arguments through ``errors``; the launch
    window and the arena are appended.  Columns are independent, so the
    windows change no column's arithmetic.

    The part of the arena a window uses is zeroed before it launches, on the
    launch's stream, so every column starts its step from the same working
    storage.  The breakage this prevents: WRF's SnowCompaction reads
    ``imelt`` of a snow layer that ShalLakeHydrology created after
    PhaseChange_Lake had set ``imelt`` for the layers that existed
    (module_sf_lake.F, an unset local in WRF itself), so the new layer took
    whatever its arena slot held from an earlier launch: another column's
    words, in a tiled run whose buffer another tile had used.  When that word
    was 1 the layer compacted as if melting.  Two identical 6-tile runs of a
    3 km HRRR case on an RTX 5090 parted at one snow-on-ice Lake Erie column
    (snow depth and the new layer's thickness first, then the column's
    fluxes, 17 Dec 2026).  Zero is "did not melt this step"; the other words
    the transcription reads before writing (a snowless column's top
    conductivity, the water-balance start) reach no output.
    """
    import numpy as np

    n = int(n)
    for col0 in range(0, n, LAKE_LAUNCH_COLUMNS):
        count = min(LAKE_LAUNCH_COLUMNS, n - col0)
        arena[:count * LAKE_ARENA_SLOTS * 8].fill(0)
        kernel(((count + 31) // 32,), (32,),
               (*args, np.int32(col0), np.int32(count), arena))


@dataclass
class LakeModel:
    """Sparse computation with horizontally addressable restart arrays.

    The persisted arrays have trailing (y, x) dimensions so the ordinary
    resident, tile and device-rank carrier preserves them without special
    packing. Only lake columns are copied into the working arrays below.
    """

    indices: Any
    columns: Any
    static: Any
    latitude: Any
    forcing: Any
    output: Any
    errors: Any
    _step_kernel: Any = None
    _needs_refresh: bool = False
    _arena: Any = None
    #: WRF's xice_threshold as module_surface_driver.F:1365-1368 selects it
    #: (0.5, or 0.02 under fractional_seaice = 1); lakeini and lake read
    #: the same value the land-surface seam runs.
    xice_threshold: float = 0.5
    #: The land-use table's water category, which lakeini gives a frozen lake.
    iswater: int = 17

    @property
    def column_count(self) -> int:
        return int(self.indices.size)

    def refresh_columns(self, fields) -> None:
        """Rebuild sparse work after a horizontal tile or rank gather."""
        import cupy as cp

        indices = cp.flatnonzero(fields["lakemask"].reshape(-1) == 1).astype(cp.int32)
        n = int(indices.size)
        if self.columns is None or self.columns.shape[1] != n:
            # Drop the old tile's work before allocating a changed occupancy.
            # Otherwise two complete lake work sets overlap at a tile switch.
            self.columns = self.static = self.latitude = None
            self.forcing = self.output = self.errors = None
            self.columns = cp.empty((LAKE_STATE_WORDS, n), cp.float32)
            self.static = cp.empty((LAKE_STATIC_WORDS, n), cp.float32)
            self.latitude = cp.empty(n, cp.float32)
            self.forcing = cp.empty((LAKE_FORCING_WORDS, n), cp.float32)
            self.output = cp.empty((LAKE_OUTPUT_WORDS, n), cp.float32)
            self.errors = cp.empty(n, cp.int32)
            self._arena = None
            self._arena = lake_arena(n)
        self.indices = indices
        cp.take(fields["lake_columns"].reshape(LAKE_STATE_WORDS, -1),
                indices, axis=1, out=self.columns)
        cp.take(fields["lake_static"].reshape(LAKE_STATIC_WORDS, -1),
                indices, axis=1, out=self.static)
        cp.take(fields["lake_latitude"].reshape(-1), indices, out=self.latitude)
        self.errors.fill(0)
        self._needs_refresh = False

    def invalidate_columns(self) -> None:
        """Defer sparse gathering until prior carrier copies have completed."""
        self._needs_refresh = True

    def step(self, fields, atmosphere, *, dt: float, precipitation) -> None:
        """Advance the complete lake model and replace its surface outputs.

        ``precipitation`` is the accumulated water amount in mm before the
        ordinary LSM clears RAINBL. The WRF driver divides it by dt itself.
        Temperature, pressure, layer thickness and water-vapor mixing ratio
        are the ordinary ARW atmospheric arrays in (level, y, x) order.
        """
        import cupy as cp
        from woof.core.kernels import get_kernel

        if self._needs_refresh:
            self.refresh_columns(fields)
        n = self.column_count
        if n == 0:
            return
        if dt <= 0:
            raise ValueError("Lake time step must be positive to convert accumulated precipitation to a rate")
        cp.take(fields["lake_columns"].reshape(LAKE_STATE_WORDS, -1),
                self.indices, axis=1, out=self.columns)
        p_interface = atmosphere["p_interface"]
        values = (
            atmosphere["temperature"][0], p_interface[0], p_interface[1],
            atmosphere["dz"][0], atmosphere["qv"][0], atmosphere["u"][0],
            atmosphere["v"][0], fields["glw"], fields["emiss"], precipitation,
            fields["swdown"], fields["albedo"],
        )
        for row, value in enumerate(values):
            self.forcing[row] = cp.asarray(value).reshape(-1)[self.indices]
        self.forcing[12] = self.latitude
        if self._step_kernel is None:
            self._step_kernel = get_kernel("lake", "lake_step_columns")
        self._arena = lake_arena(n, self._arena)
        launch_lake_columns(
            self._step_kernel, n,
            (n, self.forcing, self.columns, self.static, self.output,
             cp.float32(dt), cp.float32(self.xice_threshold), self.errors),
            self._arena)
        self.check_errors()
        fields["lake_columns"].reshape(LAKE_STATE_WORDS, -1)[:, self.indices] = self.columns
        for row, (name, _) in enumerate(LAKE_OUTPUT_LAYOUT):
            fields[name].reshape(-1)[self.indices] = self.output[row]

    def check_errors(self) -> None:
        """Raise the WRF fatal condition before committing surface fluxes."""
        if self.column_count:
            code = int(self.errors.max().item())
            if code:
                raise RuntimeError(
                    f"WRF CLM lake rejected a column at module_sf_lake.F:{code}; "
                    "its state and fluxes were not committed")


def runs_as_ice(fields, indices, share, threshold):
    """The lake cells the land model would run as ice, which the lake columns take over.

    lakeini reads the ice share alone.  NOAA's start (``seaice_threshold =
    271.4``) also gives the ice class to a lake whose input skin is colder than
    that and whose share is 0: 50 of 577 lake cells of a 3 km New York start
    from HRRR (3 February 2026) and 31 of 6,113 from GFS, most of them the
    Finger Lakes and Lake Champlain.  Their lake columns held open water while
    the surface layer had ice under it and the lake took the sun by the ice's
    albedo.  ``GPUWM_WRF_EXACT=1`` keeps lakeini's own test.
    """
    frozen = share > share.dtype.type(threshold)
    if WRF_EXACT or "xland" not in fields:
        return frozen
    return frozen | (fields["xland"].reshape(-1)[indices] < 1.5)


def hand_frozen_lakes_to_water(fields, indices, frozen, iswater) -> None:
    """lakeini:5040-5046: a frozen lake cell leaves the sea-ice branch for the lake columns."""
    import cupy as cp

    for name, value in (("ivgtyp", int(iswater)), ("xland", 2.0), ("xice", 0.0)):
        if name in fields:
            target = fields[name].reshape(-1)
            target[indices] = cp.where(frozen, value, target[indices])


def snow_from_the_start(columns, tsk, xp) -> None:
    """Give the snow on a lake the start's own temperature, in place.

    lakeini (WRF:5354) starts every snow layer on a lake at 250 K. HRRR does not meet that: its lakes carry on from
    hour to hour. A cold start does: on 22 December 2026 the lakes of southern Alaska began at 269 to 271 K, and Iliamna
    Lake's 2 m air was 6 K colder after one hour and 7.7 K colder than the land beside it after three. The layers take
    the straight line from the source's skin to the top of the lake's ice, neither above freezing. Strict numerics and
    ``GPUWM_WRF_EXACT=1`` keep the 250 K.
    """
    at = _layout_offsets(LAKE_STATE_LAYOUT)
    first, dz = at["t_soisno3d"][0], at["dz3d"][0]
    held = xp.arange(LAKE_SNOW_LAYERS)[:, None] >= LAKE_SNOW_LAYERS + columns[at["snl2d"][0]][None]
    thick = xp.where(held, columns[dz:dz + LAKE_SNOW_LAYERS], 0.0)
    below = xp.cumsum(thick, axis=0)
    share = (below - 0.5 * thick) / xp.maximum(below[-1:], 1e-6)
    freezing = 273.15
    top, base = xp.minimum(tsk, freezing), xp.minimum(columns[at["t_lake3d"][0]], freezing)
    snow = columns[first:first + LAKE_SNOW_LAYERS]
    columns[first:first + LAKE_SNOW_LAYERS] = xp.where(held, top + (base - top) * share, snow).astype(columns.dtype)


def initialize_lake(
        fields, *, latitude, lake_depth=None, lake_depth_flag=None,
        use_lakedepth=LAKE_DEFAULT_USE_DEPTH,
        lakedepth_default=LAKE_DEFAULT_DEPTH, iswater=17,
        xice_threshold: float = 0.5, initial_state=None) -> LakeModel:
    """Run WRF lakeini for the explicit mask and retain restart storage.

    WRF defaults to using the bathymetry field. A missing bathymetry dataset
    fails by name; ``use_lakedepth=0`` explicitly selects the WRF 50 m default.
    Nonpositive values in an available field also use lakedepth_default,
    exactly as WRF does. A missing lake mask means no lake columns.
    ``xice_threshold`` is the run's sea-ice threshold (0.5, or 0.02 under
    ``fractional_seaice = 1``), read by lakeini and by every lake step.
    """
    import cupy as cp
    from woof.core.kernels import get_kernel

    threshold = float(xice_threshold)
    if not (0.0 < threshold <= 1.0):
        raise ValueError(
            f"lake xice_threshold must be in (0, 1], got {xice_threshold!r}")
    shape = fields["tsk"].shape
    mask = cp.asarray(fields["lakemask"]) if "lakemask" in fields else cp.zeros(shape, cp.float32)
    if mask.shape != shape:
        raise ValueError("Lake mask must cover the surface grid to avoid shifting lake fluxes onto land")
    fields.setdefault("lakemask", mask)
    indices = cp.flatnonzero(mask.reshape(-1) == 1).astype(cp.int32)
    n = int(indices.size)
    if use_lakedepth not in (0, 1):
        raise ValueError(
            f"use_lakedepth={use_lakedepth!r} must be 0 (lakedepth_default "
            "everywhere) or 1 (the LAKE_DEPTH bathymetry): WRF's lakeini "
            "defines no other depth rule, so another value would start the "
            "lake columns at depths the run did not name")
    if lake_depth is None:
        lake_depth = fields.get("lake_depth")
    has_depth = lake_depth is not None
    depth_flag = int(has_depth) if lake_depth_flag is None else int(lake_depth_flag)
    if n and use_lakedepth == 1 and (not has_depth or depth_flag == 0):
        raise ValueError(
            "sf_lake_physics=1 with use_lakedepth=1 requires LAKE_DEPTH; "
            "missing bathymetry would silently replace the requested lake depths. "
            "Prepare lake-depth geography or set use_lakedepth=0 for the WRF default depth")
    if latitude is None:
        if n:
            raise ValueError("Lake columns require latitude for the latitude-dependent eddy diffusivity")
        lat = cp.zeros(shape, cp.float32)
    else:
        lat = cp.asarray(latitude, dtype=cp.float32)
        if lat.ndim == 0:
            lat = cp.full(shape, lat, cp.float32)
        elif lat.shape == shape:
            lat = cp.ascontiguousarray(lat)
        else:
            raise ValueError("Lake latitude must cover the surface grid for the latitude-dependent eddy diffusivity")
        if n and not bool(cp.all(cp.isfinite(lat.reshape(-1)[indices])).item()):
            raise ValueError("Lake latitude must be finite for the latitude-dependent eddy diffusivity")
    present = [name in fields for name in LAKE_RESTART_FIELDS]
    if any(present) and not all(present):
        raise ValueError("Incomplete lake restart would discard water, ice or sediment heat storage")
    if all(present):
        if (fields["lake_columns"].shape != (LAKE_STATE_WORDS, *shape)
                or fields["lake_static"].shape != (LAKE_STATIC_WORDS, *shape)
                or fields["lake_latitude"].shape != shape):
            raise ValueError(
                "Lake restart dimensions disagree with the surface grid: "
                f"lake_columns {tuple(fields['lake_columns'].shape)}, "
                f"lake_static {tuple(fields['lake_static'].shape)} and "
                f"lake_latitude {tuple(fields['lake_latitude'].shape)} must "
                f"be ({LAKE_STATE_WORDS}, ...), ({LAKE_STATIC_WORDS}, ...) "
                f"and (...) over {tuple(shape)}. The lake kernels index "
                "this storage by surface cell, so a restart from another "
                "grid would hand each lake column another cell's water, "
                "ice and sediment state")
        if (not all(fields[name].dtype == cp.float32 for name in LAKE_RESTART_FIELDS)
                or not all(fields[name].flags.c_contiguous for name in LAKE_RESTART_FIELDS)):
            raise ValueError("Lake restart requires contiguous float32 arrays to preserve the kernel memory layout")
    else:
        fields["lake_columns"] = cp.zeros((LAKE_STATE_WORDS, *shape), cp.float32)
        fields["lake_static"] = cp.zeros((LAKE_STATIC_WORDS, *shape), cp.float32)
        fields["lake_latitude"] = lat
    owner = LakeModel(None, None, None, None, None, None, None,
                      xice_threshold=threshold, iswater=int(iswater))
    owner.refresh_columns(fields)
    if n and not all(present):
        seed = cp.empty((5, n), cp.float32)
        for row, name in ((0, "isltyp"), (2, "tsk"), (3, "snow"), (4, "xice")):
            if name in fields:
                seed[row] = cp.asarray(fields[name]).reshape(-1)[indices]
            elif name in ("snow", "xice"):
                seed[row].fill(0)
            else:
                raise ValueError(f"Lake initialization requires {name} for its sediment or thermal state")
        if bool(cp.any((seed[0] < 1) | (seed[0] > 19)).item()):
            raise ValueError("Lake soil categories must be in WRF's 1..19 table to avoid out-of-bounds sediment properties")
        if has_depth:
            depth = cp.asarray(lake_depth, dtype=cp.float32)
            if depth.shape != shape:
                raise ValueError("LAKE_DEPTH must cover the surface grid to avoid assigning bathymetry to the wrong lake")
            seed[1] = depth.reshape(-1)[indices]
        else:
            seed[1].fill(0)
        if not bool(cp.all(cp.isfinite(seed)).item()):
            raise ValueError(
                "Lake initial soil, depth, temperature, snow and ice must "
                "be finite: lakeini builds every layer temperature and "
                "thickness of a lake column from them, so one value that "
                "is not finite makes that column's whole initial profile "
                "not finite")
        owner._arena = lake_arena(n, owner._arena)
        launch_lake_columns(
            get_kernel("lake", "lake_init_columns"), n,
            (n, seed, owner.columns, owner.static, int(use_lakedepth), depth_flag,
             cp.float32(lakedepth_default), cp.float32(threshold), owner.errors),
            owner._arena)
        owner.check_errors()
        if initial_state:
            from woof.ingest.lake_state import FIELDS
            supplied = cp.full((len(FIELDS), n), cp.nan, cp.float32)
            for row, name in enumerate(FIELDS):
                if name in initial_state:
                    value = cp.asarray(initial_state[name], cp.float32)
                    if value.shape != shape:
                        raise ValueError(f"lake initial {name} must match the surface grid")
                    supplied[row] = value.reshape(-1)[indices]
            equivalent_ice = supplied[4] * supplied[5]
            if bool(cp.any(cp.isfinite(equivalent_ice) & (equivalent_ice > owner.static[0])).item()):
                raise ValueError("lake source equivalent ice thickness exceeds model bathymetry; binding would discard ice volume")
            get_kernel("lake", "lake_bind_source_columns")(
                ((n+127)//128,), (128,), (n, supplied, owner.columns, owner.static))
        if not strict_promised():
            snow_from_the_start(owner.columns, seed[2], cp)
        fields["lake_columns"].reshape(LAKE_STATE_WORDS, -1)[:, indices] = owner.columns
        fields["lake_static"].reshape(LAKE_STATIC_WORDS, -1)[:, indices] = owner.static
        # WRF lakeini:5040-5046 converts frozen masked lake points from the
        # generic sea-ice branch to lake water before the first surface call,
        # at the run's threshold (the HRRR v4.1.21 fork's surface driver
        # makes the same handover at :1452-1461, ``xice > xice_threshold``),
        # so under fractional_seaice = 1 a lake cell above 0.02 leaves the
        # sea-ice seam exactly as the lake kernel above saw it leave.
        hand_frozen_lakes_to_water(fields, indices, runs_as_ice(fields, indices, seed[4], threshold), iswater)
    return owner

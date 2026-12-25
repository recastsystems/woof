"""Worldwide map-projection grids with WPS conventions.

This module hosts the shared projected-grid machinery (staggered
coordinate arrays, derived fields, WPS nest registration, namelist and
experiment-config dispatch) plus the Mercator and polar-stereographic
projections.  The Lambert conformal class lives in
:mod:`woof.static.lambert` (unchanged math, now on the shared base).

The projection math is transcribed from WRF v4.6.1
``share/module_llxy.F`` (commit d66e442fccc04111067e29274c9f9eaccc3cef28,
the same code WPS geogrid links): ``set_merc``:1307, ``llij_merc``:1334,
``ijll_merc``:1358, ``set_ps``:696, ``llij_ps``:732, ``ijll_ps``:777.
The derived MAPFAC_* and SINALPHA/COSALPHA formulas are transcribed from
WPS v4.6.0 ``geogrid/src/process_tile_module.F`` ``get_map_factor``
(:1735) and ``get_rotang`` (:1920) -- the code that populates geo_em.
Every branch is gated at binary64 against the committed oracle fixture
``tests/data/llxy_oracle/`` built from the pristine pinned source by
``tools/llxy_wrf461_oracle/build_llxy.py`` (measured max-ULP ceilings
recorded in ``tests/test_projection_oracle.py``).

Wind-rotation convention (the one the stored SINALPHA/COSALPHA fields
follow, per ``get_rotang``): ``alpha = wrap(stand_lon - lon) * cone``
with the Lambert cone from ``lc_cone`` (positive in both hemispheres),
``cone == 1`` for polar stereographic, and identically zero for
Mercator.  There is *no* hemisphere factor in the authority.  The
previous ``hemi *`` factor in the product's Lambert ``rotation_m`` was
an unreachable southern-hemisphere guess (the wizard refused SH); it
multiplied by exactly ``1.0`` on every reachable grid, so dropping it
leaves every northern-hemisphere field byte-identical while making the
southern branch follow geogrid.

That authority names geogrid's *field*, not the angle.  On a southern
Lambert or polar grid the meridians close toward the south, so the true
angle has the other sign, and metgrid turns the winds with it
(``rotate_winds_module.F:173,224`` multiply by ``hemi``).  Winds are
therefore turned with :meth:`ProjectedGrid.wind_rotation` in every mode;
the stored field is geogrid's in strict numerics and the true angle in the
fast default, which the Coriolis turn, the drag, the slopes, the ocean's
stress and every map of the wind read.

Registration, nesting, Coriolis, and constants are shared verbatim with
the Lambert implementation; see :mod:`woof.static.lambert` for the
geo_em-arbitrated conventions.
"""
from __future__ import annotations

from fractions import Fraction
import math
import weakref
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from woof.core import host_libm
from woof.fortran_namelist import parse_namelist

if TYPE_CHECKING:
    from woof.experiment import ExperimentConfig

#: Earth radius (m) -- module_llxy.F:152 (WPS uses the same value).
EARTH_RADIUS_M = 6370000.0
#: Earth angular velocity (rad/s) -- WPS constants_module OMEGA_E.  This is
#: the value geogrid bakes into geo_em F/E; do not "fix" it to WRF's EOMEG.
OMEGA_E = 7.292e-5

_RAD_PER_DEG = np.pi / 180.0
_DEG_PER_RAD = 180.0 / np.pi

#: WPS map_proj string -> WRF header integer (module_llxy PROJ_* codes).
WRF_MAP_PROJ_CODES = {"lambert": 1, "polar": 2, "mercator": 3}
#: WRF header integer -> WPS map_proj string.
WPS_MAP_PROJ_NAMES = {code: name for name, code
                      in WRF_MAP_PROJ_CODES.items()}
#: The index a WPS/WRF domain's own grid starts at: &geogrid s_we/s_sn
#: declare it and every such grid runs WPS_WINDOW_START..e_we, which is
#: why a declared start is normalized rather than folded into the nest
#: layout (i_parent_start is the offset into the PARENT; folding s_we
#: into it would translate the domain and build a different grid).
WPS_WINDOW_START = 1

#: wrfout MAP_PROJ_CHAR values, keyed by WPS map_proj string.
MAP_PROJ_CHARS = {"lambert": "Lambert Conformal",
                  "polar": "Polar Stereographic",
                  "mercator": "Mercator"}

# The WPS names of the projections that are implemented, in one place.
# Every door that enumerates them -- this module's own dispatch and the
# namelist support report -- reads this, and reads it ON CALL, so a
# projection added to WRF_MAP_PROJ_CODES is admitted everywhere at once
# instead of everywhere the same tuple was typed again.
def implemented_projections() -> tuple[str, ...]:
    """The implemented WPS ``map_proj`` names, from the code table."""

    return tuple(sorted(WRF_MAP_PROJ_CODES))


def latlon_blocker() -> str:
    """What regular/rotated latitude-longitude needs and does not have.

    ONE sentence, published here because the projection module is what
    would have to grow it.  The refusal itself is unchanged; it was
    typed out separately in three places, so this is what keeps them
    from drifting apart while it stands.
    """

    return ("regular/rotated latitude-longitude needs angular dx/dy "
            "rather than metre spacing and WRF's global/pole polar "
            "filter; rotated grids also need pole_lat/pole_lon state and "
            "the map_proj == 6 curvature branch")


#: WRF's header code for the regular/rotated latitude-longitude grid.
WRF_LATLON_MAP_PROJ = 6

#: Every spelling of that grid a namelist or a door hands in, normalized
#: (lower case, ``_`` -> ``-``).  WPS itself spells it 'lat-lon'.
LATLON_SPELLINGS = frozenset({
    "lat-lon", "latlon", "regular-ll", "rotated-lat-lon", "rotated-ll",
})


def is_latlon_map_proj(value) -> bool:
    """Is ``value`` (a WPS string or a WRF MAP_PROJ code) the lat-lon grid?"""

    if isinstance(value, str):
        return value.strip().lower().replace("_", "-") in LATLON_SPELLINGS
    try:
        return int(float(value)) == WRF_LATLON_MAP_PROJ
    except (TypeError, ValueError, OverflowError):
        return False


def latlon_refusal() -> str:
    """The named refusal every door gives a lat-lon grid in this release.

    It names what is unsupported and the breakage it prevents: the grid
    would otherwise be read the way a conformal grid is, with ONE
    isotropic map factor, where a lat-lon grid has distinct x and y map
    factors (and, rotated, a pole), so its winds, pressure gradients and
    geography would be placed wrong.
    """

    return ("map_proj lat-lon (WRF 6) is not supported in this release; "
            "the grid would be read with conformal map factors (one "
            "isotropic factor in place of lat-lon's separate x and y "
            "factors, no rotated pole), so its winds, pressure gradients "
            "and geography would be mis-placed")


class LatLonProjectionRefusal(NotImplementedError, ValueError):
    """A lat-lon grid refused by name.

    A ``NotImplementedError`` (what an unimplemented projection has
    always raised) that is ALSO a ``ValueError``, so the doors that turn
    ``ValueError`` into a printed sentence print this one instead of
    escaping with a traceback.
    """


def _free_rust_grid_handle(handle: int) -> None:
    """weakref.finalize target: release a crate grid handle, silently
    tolerating a bridge already torn down at interpreter exit."""
    try:
        from . import rust_bridge
        rust_bridge.grid_free(handle)
    except Exception:
        pass


def _given_number(value):
    """A caller-supplied index as the JSON number that spells it exactly."""
    if isinstance(value, bool):
        raise TypeError(f"a grid index cannot be a boolean, got {value!r}")
    number = float(value)
    return int(number) if number.is_integer() else number


def _wrap180(dlon):
    """Wrap a longitude difference into (-180, 180] (module_llxy cut-zone)."""
    d = np.asarray(dlon, dtype=np.float64)
    d = np.where(d > 180.0, d - 360.0, d)
    d = np.where(d < -180.0, d + 360.0, d)
    return d


def _stores_geogrids_rotation() -> bool:
    """Strict numerics store SINALPHA as geogrid writes it."""
    from woof import numerics, wrf_exact
    return wrf_exact.ENABLED or numerics.peek() == "strict"


def stored_sinalpha(sinalpha, longitude, *, map_proj, truelat1, stand_lon):
    """A WPS or WRF file's SINALPHA as the model stores it.

    geogrid's field has the northern sign on a southern Lambert or polar grid
    too (the module text).  Strict numerics keep the file's words; the fast
    default stores the true angle, which the field already is where its sign
    is not geogrid's.
    """
    if (int(map_proj) not in (1, 2) or float(truelat1) >= 0.0
            or _stores_geogrids_rotation()):
        return sinalpha
    west = _wrap180(float(stand_lon) - np.asarray(longitude, dtype=np.float64))
    geogrids = float(np.sum(np.asarray(sinalpha, dtype=np.float64) * west)) > 0.0
    return -np.asarray(sinalpha) if geogrids else sinalpha


class ProjectedGrid:
    """Shared machinery for one WRF domain on a conformal projection.

    Subclasses (:class:`~woof.static.lambert.LambertGrid`,
    :class:`MercatorGrid`, :class:`PolarStereoGrid`) provide
    ``ij_to_latlon``, ``latlon_to_ij``, ``map_factor`` and ``rotation``;
    everything else -- grid registration, staggered coordinate arrays,
    MAPFAC/Coriolis/rotation field assembly, and WPS parent_start/ratio
    nest arithmetic -- is identical across projections and lives here.

    Constructor signature is uniform across projections (parameters a
    projection does not use are validated and stored for receipts but
    do not enter its math; e.g. Mercator ignores ``truelat2`` and
    ``stand_lon`` exactly as WPS does).
    """

    #: WPS map_proj string; set by each subclass.
    map_proj: str = ""

    #: Placement-translation bookkeeping (see :meth:`translated`):
    #: ``None``/zero on ordinary grids; a translated grid carries its
    #: reference grid and the exact integer index offset onto it.
    _translation_reference = None
    _translation_offset = (0, 0)

    #: How :meth:`nest` placed this grid: ``(parent, i_parent_start,
    #: j_parent_start, parent_grid_ratio)``.  ``None`` on a grid built
    #: directly, whose constructor arguments are its whole definition.
    _nest_placement = None

    def __init__(self, ref_lat: float, ref_lon: float, truelat1: float,
                 truelat2: float, stand_lon: float, dx: float, dy: float,
                 e_we: int, e_sn: int,
                 known_x: float | None = None, known_y: float | None = None,
                 moad_cen_lat: float | None = None,
                 moad_cen_lon: float | None = None):
        if abs(dx - dy) > 1e-9 * abs(dx):
            raise ValueError(
                f"{type(self).__name__} requires dx == dy, "
                f"got {dx} != {dy}")
        self.ref_lat = float(ref_lat)
        self.ref_lon = float(ref_lon)
        self.truelat1 = float(truelat1)
        self.truelat2 = float(truelat2)
        self.stand_lon = float(stand_lon)
        self.dx = float(dx)
        self.dy = float(dy)
        self.e_we = int(e_we)
        self.e_sn = int(e_sn)
        centered_reference = known_x is None and known_y is None
        self.known_x = self.e_we / 2.0 if known_x is None else float(known_x)
        self.known_y = self.e_sn / 2.0 if known_y is None else float(known_y)
        self.moad_cen_lat = (self.ref_lat if moad_cen_lat is None
                             else float(moad_cen_lat))
        self.moad_cen_lon = (self.ref_lon if moad_cen_lon is None
                             else float(moad_cen_lon))
        # map_set (module_llxy.F:533-537): hemisphere from truelat1 for
        # every dx-carrying projection.
        self.hemi = -1.0 if self.truelat1 < 0.0 else 1.0
        self._setup()
        self._center_is_anchor = centered_reference
        if centered_reference:
            # Avoid a projection round-trip for d01: besides being exact,
            # this preserves the global-attribute bytes of the legacy path.
            self.cen_lat = self.ref_lat
            self.cen_lon = self.ref_lon
        else:
            cen_lat, cen_lon = self.ij_to_latlon(self.e_we / 2.0,
                                                 self.e_sn / 2.0)
            self.cen_lat = float(cen_lat)
            self.cen_lon = float(cen_lon)

    # -- per-projection hooks ------------------------------------------------

    def _setup(self) -> None:
        """set_* transcription: derive projection state from the known
        point (subclass responsibility)."""
        raise NotImplementedError

    def ij_to_latlon(self, x, y):
        raise NotImplementedError

    def latlon_to_ij(self, lat, lon):
        raise NotImplementedError

    def map_factor(self, lat):
        raise NotImplementedError

    def rotation(self, lon):
        """(SINALPHA, COSALPHA) at longitudes LON (get_rotang
        transcription; subclass responsibility)."""
        raise NotImplementedError

    # -- definition ------------------------------------------------------------

    def definition(self) -> dict[str, object]:
        """The exact values this grid is defined by, and nothing derived.

        Every number here was supplied by a caller (a namelist or config
        value, an integer start, ratio or offset) and none came out of
        projection arithmetic, so two machines that build the same grid
        agree on this record to the bit whatever their math libraries
        round.  A grid built directly carries its constructor arguments.
        A nest carries its parent's definition and the start/ratio that
        place it, because its own reference point is computed through the
        parent's transform.  A translated grid carries its reference's
        definition and the whole-cell offset.
        """
        base = self._translation_reference
        if base is not None:
            di, dj = self._translation_offset
            return {
                "translated_from": base.definition(),
                "offset_cells": [int(di), int(dj)],
                "e_we": int(self.e_we), "e_sn": int(self.e_sn),
            }
        if self._nest_placement is not None:
            parent, i_start, j_start, ratio = self._nest_placement
            return {
                "nest_of": parent.definition(),
                "i_parent_start": _given_number(i_start),
                "j_parent_start": _given_number(j_start),
                "parent_grid_ratio": int(ratio),
                "dx": self.dx, "dy": self.dy,
                "e_we": int(self.e_we), "e_sn": int(self.e_sn),
            }
        return {
            "map_proj": self.map_proj,
            "ref_lat": self.ref_lat, "ref_lon": self.ref_lon,
            "truelat1": self.truelat1, "truelat2": self.truelat2,
            "stand_lon": self.stand_lon,
            "dx": self.dx, "dy": self.dy,
            "e_we": int(self.e_we), "e_sn": int(self.e_sn),
            "known_x": self.known_x, "known_y": self.known_y,
            "moad_cen_lat": self.moad_cen_lat,
            "moad_cen_lon": self.moad_cen_lon,
        }

    @property
    def anchor_is_given(self) -> bool:
        """Whether ``ref_lat``/``ref_lon`` are caller-supplied values.

        True for a grid built directly (a root).  False for a nest, whose
        reference point comes out of its parent's transform, and for a
        grid translated from one.
        """
        grid = self
        while grid._translation_reference is not None:
            grid = grid._translation_reference
        return grid._nest_placement is None

    @property
    def center_is_given(self) -> bool:
        """Whether ``cen_lat``/``cen_lon`` are the given anchor itself.

        True only for a grid built directly on its centred default
        reference, whose centre is a copy of that reference; every other
        centre is computed through the projection.
        """
        return bool(getattr(self, "_center_is_anchor", False)
                    and self.anchor_is_given)

    @property
    def wrf_map_proj(self) -> int:
        """WRF header MAP_PROJ integer (1=lambert, 2=polar, 3=mercator)."""
        return WRF_MAP_PROJ_CODES[self.map_proj]

    @property
    def map_proj_char(self) -> str:
        """wrfout MAP_PROJ_CHAR string."""
        return MAP_PROJ_CHARS[self.map_proj]

    # -- the Rust seam (fixed-means-default) --------------------------------
    #
    # The staggered coordinate arrays and derived fields below route to
    # the static-fields cdylib by default; the numpy bodies stay as the
    # parity reference and the explicit fallback (WOOF_STATIC_PYTHON=1
    # or an unloadable library), reported once per operation through
    # woof.static.rust_bridge.route.  Scalar ij<->latlon transforms
    # stay Python: they are orchestration-scale (namelist corners, nest
    # anchors) and bit-equal to the Rust f64 path by the lane-1 ledger.

    def _rust_spec(self) -> dict:
        """This grid as the crate's GridSpec JSON document (total: every
        default -- known point, MOAD centre -- is already resolved)."""
        return {
            "kind": self.map_proj,
            "ref_lat": self.ref_lat, "ref_lon": self.ref_lon,
            "truelat1": self.truelat1, "truelat2": self.truelat2,
            "stand_lon": self.stand_lon,
            "dx": self.dx, "dy": self.dy,
            "e_we": self.e_we, "e_sn": self.e_sn,
            "known_x": self.known_x, "known_y": self.known_y,
            "moad_cen_lat": self.moad_cen_lat,
            "moad_cen_lon": self.moad_cen_lon,
        }

    def _rust_handle(self, bridge) -> int:
        """The cached crate grid handle for this instance.

        A translated grid crosses as reference handle + integer offset
        (`gpuwm_static_grid_translated`) so the crate delegates through
        the reference's own floats exactly as :meth:`translated`
        documents; every other grid crosses as its resolved spec.  A
        crate refusal here PROPAGATES: with the bridge loaded, a spec
        the crate refuses is a defect, and a silent fallback would hide
        it (fixed-means-default).
        """
        handle = self.__dict__.get("_rust_grid_handle")
        if handle is not None:
            return handle
        base = self._translation_reference
        if base is None:
            handle = bridge.grid_new(self._rust_spec())
        else:
            di, dj = self._translation_offset
            handle = bridge.grid_translated(
                base._rust_handle(bridge), di, dj, self.e_we, self.e_sn)
        self.__dict__["_rust_grid_handle"] = handle
        weakref.finalize(self, _free_rust_grid_handle, handle)
        return handle

    def _stagger_shape(self, stagger: int) -> tuple[int, int]:
        return {
            0: (self.e_sn - 1, self.e_we - 1),  # mass
            1: (self.e_sn - 1, self.e_we),      # U
            2: (self.e_sn, self.e_we - 1),      # V
            3: (self.e_sn, self.e_we),          # corner
        }[stagger]

    def _rust_sampling_handle(self, bridge) -> int:
        """Keep the integer nest ancestry instead of rounded Python anchors.

        Public coordinate arrays keep their original handle and qualification.
        The sampler derives every nest anchor through portable Rust arithmetic.
        """
        if self._translation_reference is None and self._nest_placement is None:
            return self._rust_handle(bridge)
        handle = self.__dict__.get("_rust_sampling_grid_handle")
        if handle is None:
            if self._translation_reference is not None:
                di, dj = self._translation_offset
                handle = bridge.grid_translated(
                    self._translation_reference._rust_sampling_handle(bridge),
                    di, dj, self.e_we, self.e_sn)
            else:
                parent, i, j, ratio = self._nest_placement
                handle = bridge.grid_nest(parent._rust_sampling_handle(bridge),
                    i, j, ratio, self.e_we, self.e_sn, self.dx, self.dy)
            self.__dict__["_rust_sampling_grid_handle"] = handle
            weakref.finalize(self, _free_rust_grid_handle, handle)
        return handle

    def _rust_arrays(self, stagger: int, kinds: tuple[int, ...]):
        """Tuple of derived arrays via the seam, or None on fallback.

        ``stagger`` is a ``rust_bridge.STAGGER_*`` code and each kind a
        ``rust_bridge.ARRAY_*`` code (lat=0, lon=1, mapfac=2, F=3, E=4,
        sinalpha=5, cosalpha=6)."""
        from . import rust_bridge
        bridge = rust_bridge.route("projection arrays")
        if bridge is None:
            return None
        handle = self._rust_handle(bridge)
        ny, nx = self._stagger_shape(stagger)
        if len(kinds) > 1:
            return bridge.grid_arrays(handle, stagger, kinds, ny, nx)
        return tuple(bridge.grid_array(handle, stagger, kind, ny, nx)
                     for kind in kinds)

    def native_static_geometry(self):
        """Generate the static geometry using one mass-coordinate pass.

        Respect subclasses overriding public fields. An unavailable native
        seam retains the existing public-method fallback and its reporting.
        """
        methods = ("mapfac_m", "mapfac_u", "mapfac_v", "coriolis_m", "rotation_m")
        if all(getattr(type(self), name) is getattr(ProjectedGrid, name)
               and name not in self.__dict__ for name in methods):
            mass = self._rust_arrays(0, (2, 3, 4, 5, 6))
            if mass is not None:
                sina, cosa = self._stored_rotation((mass[3], mass[4]))
                return {"MAPFAC_M": mass[0], "MAPFAC_U": self.mapfac_u(),
                        "MAPFAC_V": self.mapfac_v(), "F": mass[1], "E": mass[2],
                        "SINALPHA": sina, "COSALPHA": cosa}
        result = {"MAPFAC_M": self.mapfac_m(), "MAPFAC_U": self.mapfac_u(),
                  "MAPFAC_V": self.mapfac_v()}
        result["F"], result["E"] = self.coriolis_m()
        result["SINALPHA"], result["COSALPHA"] = self.rotation_m()
        return result

    # -- staggered coordinate arrays ----------------------------------------

    def _grid_xy(self, xoff: float, yoff: float, nx: int, ny: int):
        x = np.arange(1, nx + 1, dtype=np.float64) + xoff
        y = np.arange(1, ny + 1, dtype=np.float64) + yoff
        return np.meshgrid(x, y)  # each (ny, nx)

    def latlon_mass(self):
        """(lat, lon) at mass points, shape (e_sn-1, e_we-1)."""
        routed = self._rust_arrays(0, (0, 1))
        if routed is not None:
            return routed
        return self.ij_to_latlon(*self._grid_xy(0.0, 0.0,
                                                self.e_we - 1, self.e_sn - 1))

    def latlon_u(self):
        """(lat, lon) at U points, shape (e_sn-1, e_we)."""
        routed = self._rust_arrays(1, (0, 1))
        if routed is not None:
            return routed
        return self.ij_to_latlon(*self._grid_xy(-0.5, 0.0,
                                                self.e_we, self.e_sn - 1))

    def latlon_v(self):
        """(lat, lon) at V points, shape (e_sn, e_we-1)."""
        routed = self._rust_arrays(2, (0, 1))
        if routed is not None:
            return routed
        return self.ij_to_latlon(*self._grid_xy(0.0, -0.5,
                                                self.e_we - 1, self.e_sn))

    def latlon_c(self):
        """(lat, lon) at corner (C/vorticity) points, shape (e_sn, e_we)."""
        routed = self._rust_arrays(3, (0, 1))
        if routed is not None:
            return routed
        return self.ij_to_latlon(*self._grid_xy(-0.5, -0.5,
                                                self.e_we, self.e_sn))

    # -- derived fields ------------------------------------------------------

    def mapfac_m(self):
        """MAPFAC_M: map factor at mass points (isotropic)."""
        routed = self._rust_arrays(0, (2,))
        if routed is not None:
            return routed[0]
        return self.map_factor(self.latlon_mass()[0])

    def mapfac_u(self):
        """MAPFAC_U: map factor at U points."""
        routed = self._rust_arrays(1, (2,))
        if routed is not None:
            return routed[0]
        return self.map_factor(self.latlon_u()[0])

    def mapfac_v(self):
        """MAPFAC_V: map factor at V points."""
        routed = self._rust_arrays(2, (2,))
        if routed is not None:
            return routed[0]
        return self.map_factor(self.latlon_v()[0])

    def coriolis_m(self):
        """(F, E) = (2*Omega*sin(lat), 2*Omega*cos(lat)) at mass points.

        The sign of F comes from sin(lat): negative in the southern
        hemisphere with no projection-specific handling, exactly as
        geogrid computes geo_em F.
        """
        routed = self._rust_arrays(0, (3, 4))
        if routed is not None:
            return routed
        lat = self.latlon_mass()[0]
        return (2.0 * OMEGA_E * np.sin(lat * _RAD_PER_DEG),
                2.0 * OMEGA_E * np.cos(lat * _RAD_PER_DEG))

    def _geogrid_rotation(self, stagger: int):
        """geogrid's get_rotang pair at one staggering (0 mass, 1 U, 2 V)."""
        routed = self._rust_arrays(stagger, (5, 6))
        if routed is not None:
            return routed
        place = (self.latlon_mass, self.latlon_u, self.latlon_v)[stagger]
        return self.rotation(place()[1])

    def turns_from_the_south(self) -> bool:
        """Whether the true angle is minus geogrid's (see the module text)."""
        return self.hemi < 0.0 and self.map_proj in ("lambert", "polar")

    def _stored_rotation(self, pair):
        """The pair the model stores: geogrid's in strict numerics."""
        if not self.turns_from_the_south() or _stores_geogrids_rotation():
            return pair
        return -pair[0], pair[1]

    def rotation_m(self):
        """The stored field (SINALPHA, COSALPHA) at mass points."""
        return self._stored_rotation(self._geogrid_rotation(0))

    def wind_rotation(self, stagger: int = 0):
        """(sin, cos) of the angle from true north to grid north, by which an
        earth-relative wind is turned onto the grid: metgrid's, in every mode.
        """
        sina, cosa = self._geogrid_rotation(stagger)
        return (-sina if self.turns_from_the_south() else sina), cosa

    def rotation_u(self):
        """The wind's rotation at U points."""
        return self.wind_rotation(1)

    def rotation_v(self):
        """The wind's rotation at V points."""
        return self.wind_rotation(2)

    # -- nesting -------------------------------------------------------------

    def nest(self, i_parent_start: int, j_parent_start: int,
             parent_grid_ratio: int, e_we: int, e_sn: int, *,
             resolved_dx: float | None = None,
             resolved_dy: float | None = None) -> "ProjectedGrid":
        """Child grid from the WPS parent_start/ratio arithmetic.

        Nest mass coordinate x sits at parent mass coordinate
        ``(i_parent_start - 0.5) + (x - 0.5)/ratio`` (cell edges align).  The
        child is a full grid of the same projection whose known point is its
        own (1, 1) mass point, located through the parent transform.
        ``resolved_dx/dy`` bind callers that own an exact root-ratio chain;
        omitted values preserve the direct one-edge ``parent spacing /
        ratio`` API.
        """
        r = int(parent_grid_ratio)
        if r < 1:
            raise ValueError(f"parent_grid_ratio must be >= 1, got {r}")
        xp = (i_parent_start - 0.5) + 0.5 / r
        yp = (j_parent_start - 0.5) + 0.5 / r
        lat11, lon11 = self.ij_to_latlon(xp, yp)
        child_dx = self.dx / r if resolved_dx is None else float(resolved_dx)
        child_dy = self.dy / r if resolved_dy is None else float(resolved_dy)
        child = type(self)(float(lat11), float(lon11), self.truelat1,
                           self.truelat2, self.stand_lon, child_dx,
                           child_dy, e_we, e_sn,
                           known_x=1.0, known_y=1.0,
                           moad_cen_lat=self.moad_cen_lat,
                           moad_cen_lon=self.moad_cen_lon)
        child._nest_placement = (self, i_parent_start, j_parent_start, r)
        return child

    def translated(self, di_cells: int, dj_cells: int, *,
                   e_we: int | None = None,
                   e_sn: int | None = None) -> "ProjectedGrid":
        """The same grid moved by a whole number of its own cells.

        The returned grid's transforms DELEGATE to the reference grid
        with an exact integer index offset (``ij_to_latlon(x, y) ->
        reference.ij_to_latlon(x + di, y + dj)``), so a cell two
        footprints share evaluates through the reference's own floats at
        the reference's own index -- the same computation, hence the
        same latitude/longitude bytes, unconditionally.  That per-cell
        bitwise stability is what lets statics rebuilt for a moved
        footprint equal the outgoing footprint's on shared ground
        (identical source + identical cells = identical bytes), which
        the relocation machinery asserts at every move rather than
        assumes.  Deliberately NOT re-anchored through a parent
        transform, and deliberately not a parameter reconstruction
        either: re-solving the pole from a shifted known point rounds in
        a different binade and can move a source-stencil selection on
        shared ground.  Translating a translated grid composes the
        offsets onto the ORIGINAL reference, so a long move chain never
        accumulates float error.

        ``e_we``/``e_sn`` re-extent the translated grid on the SAME
        lattice (omitted keeps the reference extent).  This is what a
        statics corridor is built on: a larger window onto
        the reference grid's own cells, whose per-cell transforms stay
        the reference's exact arithmetic, so a footprint cropped out of
        a corridor build equals a direct footprint build bitwise.
        """
        di = int(di_cells)
        dj = int(dj_cells)
        if (di, dj) != (di_cells, dj_cells):
            raise ValueError(
                f"a placement translation is a whole number of cells, got "
                f"({di_cells!r}, {dj_cells!r})")
        base = self._translation_reference
        if base is None:
            base = self
            di_total, dj_total = di, dj
        else:
            di0, dj0 = self._translation_offset
            di_total, dj_total = di0 + di, dj0 + dj
        e_we = self.e_we if e_we is None else int(e_we)
        e_sn = self.e_sn if e_sn is None else int(e_sn)
        if e_we < 2 or e_sn < 2:
            raise ValueError(
                f"a translated extent needs at least one cell per axis, "
                f"got e_we={e_we}, e_sn={e_sn}")
        cls = type(base)
        translated_cls = _TRANSLATED_GRID_CLASSES.get(cls)
        if translated_cls is None:
            translated_cls = type(
                "Translated" + cls.__name__,
                (_TranslatedGridMixin, cls), {})
            _TRANSLATED_GRID_CLASSES[cls] = translated_cls
        new = translated_cls(
            base.ref_lat, base.ref_lon, base.truelat1, base.truelat2,
            base.stand_lon, base.dx, base.dy, e_we, e_sn,
            known_x=base.known_x - di_total,
            known_y=base.known_y - dj_total,
            moad_cen_lat=base.moad_cen_lat,
            moad_cen_lon=base.moad_cen_lon)
        new._translation_reference = base
        new._translation_offset = (di_total, dj_total)
        # Metadata recomputed through the delegated transform, so the
        # moved footprint's centre is exact reference arithmetic too.
        cen_lat, cen_lon = new.ij_to_latlon(new.e_we / 2.0,
                                            new.e_sn / 2.0)
        new.cen_lat = float(cen_lat)
        new.cen_lon = float(cen_lon)
        new._center_is_anchor = False
        return new


#: One dynamically created Translated<X> subclass per projection class,
#: so ``isinstance(translated_grid, LambertGrid)`` (and every other
#: projection dispatch) keeps working.
_TRANSLATED_GRID_CLASSES: dict[type, type] = {}


class _TranslatedGridMixin:
    """Delegates the projection transforms to the reference grid with an
    exact integer index offset.  Until ``_translation_reference`` is set
    (i.e. during ``__init__``'s own centre computation) the ordinary
    class transforms apply; :meth:`ProjectedGrid.translated` re-derives
    the centre once the delegation is live."""

    def ij_to_latlon(self, x, y):
        reference = self._translation_reference
        if reference is None:
            return super().ij_to_latlon(x, y)
        di, dj = self._translation_offset
        return reference.ij_to_latlon(
            np.asarray(x, dtype=np.float64) + float(di),
            np.asarray(y, dtype=np.float64) + float(dj))

    def latlon_to_ij(self, lat, lon):
        reference = self._translation_reference
        if reference is None:
            return super().latlon_to_ij(lat, lon)
        di, dj = self._translation_offset
        x, y = reference.latlon_to_ij(lat, lon)
        return x - float(di), y - float(dj)


class MercatorGrid(ProjectedGrid):
    """One WRF domain on a Mercator projection (WPS ``map_proj='mercator'``).

    Transcription of ``set_merc``/``llij_merc``/``ijll_merc``
    (module_llxy.F:1307/1334/1358).  The projection is anchored at the
    known point's longitude (``lon1``); ``stand_lon`` does not enter the
    Mercator math (exactly as in module_llxy), and the wind rotation is
    identically zero (get_rotang).  ``truelat1`` is the latitude at
    which ``dx`` is true; ``truelat2`` is carried for receipts only.
    """

    map_proj = "mercator"

    def _setup(self) -> None:
        # --- set_merc transcription (module_llxy.F:1307) ---
        clain = np.cos(_RAD_PER_DEG * self.truelat1)
        self.dlon = self.dx / (EARTH_RADIUS_M * clain)
        self.rsw = 0.0
        if self.ref_lat != 0.0:
            self.rsw = float(
                host_libm.log(host_libm.tan(
                    0.5 * ((self.ref_lat + 90.0) * _RAD_PER_DEG)))
                / self.dlon)
        self.dlon = float(self.dlon)

    def ij_to_latlon(self, x, y):
        """Transcription of ijll_merc (module_llxy.F:1358), vectorized."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        lat = (2.0 * host_libm.arctan(host_libm.exp(
                   self.dlon * (self.rsw + y - self.known_y)))
               * _DEG_PER_RAD - 90.0)
        lon = (x - self.known_x) * self.dlon * _DEG_PER_RAD + self.ref_lon
        lon = np.where(lon > 180.0, lon - 360.0, lon)
        lon = np.where(lon < -180.0, lon + 360.0, lon)
        return lat, lon

    def latlon_to_ij(self, lat, lon):
        """Transcription of llij_merc (module_llxy.F:1334), vectorized."""
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        deltalon = _wrap180(lon - self.ref_lon)
        i = self.known_x + (deltalon / (self.dlon * _DEG_PER_RAD))
        j = (self.known_y
             + (host_libm.log(host_libm.tan(
                 0.5 * ((lat + 90.0) * _RAD_PER_DEG))))
             / self.dlon - self.rsw)
        return i, j

    def map_factor(self, lat):
        """get_map_factor PROJ_MERC branch (process_tile_module.F:1801):
        sin(colat0) / sin(colat); equals 1 at truelat1."""
        lat = np.asarray(lat, dtype=np.float64)
        colat0 = _RAD_PER_DEG * (90.0 - self.truelat1)
        colat = _RAD_PER_DEG * (90.0 - lat)
        return np.sin(colat0) / np.sin(colat)

    def rotation(self, lon):
        """get_rotang PROJ_MERC branch: rotation is identically zero."""
        lon = np.asarray(lon, dtype=np.float64)
        return np.zeros_like(lon), np.ones_like(lon)


class PolarStereoGrid(ProjectedGrid):
    """One WRF domain on a polar stereographic projection
    (WPS ``map_proj='polar'``), either pole.

    Transcription of ``set_ps``/``llij_ps``/``ijll_ps``
    (module_llxy.F:696/732/777).  The pole (``hemi`` from the sign of
    ``truelat1``) is the projection centre; ``truelat1`` is the
    latitude where ``dx`` is true and ``stand_lon`` is the longitude
    parallel to +y.  ``truelat2`` is carried for receipts only.
    """

    map_proj = "polar"

    def _setup(self) -> None:
        # --- set_ps transcription (module_llxy.F:696) ---
        self.rebydx = EARTH_RADIUS_M / self.dx
        reflon = self.stand_lon + 90.0
        scale_top = 1.0 + self.hemi * np.sin(self.truelat1 * _RAD_PER_DEG)
        ala1 = self.ref_lat * _RAD_PER_DEG
        self.rsw = float(self.rebydx * np.cos(ala1) * scale_top
                         / (1.0 + self.hemi * np.sin(ala1)))
        alo1 = (self.ref_lon - reflon) * _RAD_PER_DEG
        self.polei = float(self.known_x - self.rsw * np.cos(alo1))
        self.polej = float(self.known_y
                           - self.hemi * self.rsw * np.sin(alo1))

    def ij_to_latlon(self, x, y):
        """Transcription of ijll_ps (module_llxy.F:777), vectorized."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        reflon = self.stand_lon + 90.0
        scale_top = 1.0 + self.hemi * np.sin(self.truelat1 * _RAD_PER_DEG)
        xx = x - self.polei
        yy = (y - self.polej) * self.hemi
        r2 = xx ** 2 + yy ** 2
        gi2 = (self.rebydx * scale_top) ** 2.0
        with np.errstate(invalid="ignore", divide="ignore"):
            lat = (_DEG_PER_RAD * self.hemi
                   * host_libm.arcsin((gi2 - r2) / (gi2 + r2)))
            arccos = host_libm.arccos(xx / np.sqrt(r2))
        lon = np.where(yy > 0, reflon + _DEG_PER_RAD * arccos,
                       reflon - _DEG_PER_RAD * arccos)
        # pole point (r2 == 0): mirror the Fortran branch explicitly.
        lat = np.where(r2 == 0.0, self.hemi * 90.0, lat)
        lon = np.where(r2 == 0.0, reflon, lon)
        lon = np.where(lon > 180.0, lon - 360.0, lon)
        lon = np.where(lon < -180.0, lon + 360.0, lon)
        return lat, lon

    def latlon_to_ij(self, lat, lon):
        """Transcription of llij_ps (module_llxy.F:732), vectorized.

        Note the source applies no cut-zone wrap to ``lon - reflon``
        (cos/sin absorb any offset); transcribed as-is.
        """
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        reflon = self.stand_lon + 90.0
        scale_top = 1.0 + self.hemi * np.sin(self.truelat1 * _RAD_PER_DEG)
        ala = lat * _RAD_PER_DEG
        rm = (self.rebydx * np.cos(ala) * scale_top
              / (1.0 + self.hemi * np.sin(ala)))
        alo = (lon - reflon) * _RAD_PER_DEG
        i = self.polei + rm * np.cos(alo)
        j = self.polej + self.hemi * rm * np.sin(alo)
        return i, j

    def map_factor(self, lat):
        """get_map_factor PROJ_PS branch (process_tile_module.F:1791):
        (1 + sin|truelat1|) / (1 + sin(sign(truelat1) * lat))."""
        lat = np.asarray(lat, dtype=np.float64)
        return ((1.0 + np.sin(_RAD_PER_DEG * abs(self.truelat1)))
                / (1.0 + np.sin(_RAD_PER_DEG
                                * np.copysign(1.0, self.truelat1) * lat)))

    def rotation(self, lon):
        """get_rotang PROJ_PS branch: alpha = wrap(stand_lon - lon)."""
        lon = np.asarray(lon, dtype=np.float64)
        alpha = _wrap180(self.stand_lon - lon) * _RAD_PER_DEG
        return np.sin(alpha), np.cos(alpha)


# ---------------------------------------------------------------------------
# namelist.wps parsing and dispatch
# ---------------------------------------------------------------------------

def projection_class(map_proj: str) -> type[ProjectedGrid]:
    """The grid class for a WPS map_proj string (lambert/mercator/polar)."""
    from woof.static.lambert import LambertGrid
    classes = {"lambert": LambertGrid, "mercator": MercatorGrid,
               "polar": PolarStereoGrid}
    key = str(map_proj).lower()
    if key not in classes:
        named = ", ".join(repr(name) for name in implemented_projections())
        if is_latlon_map_proj(key):
            raise LatLonProjectionRefusal(
                f"{latlon_refusal()} (map_proj {map_proj!r}; implemented: "
                f"{named}); {latlon_blocker()}")
        raise NotImplementedError(
            f"map_proj {map_proj!r} not supported (implemented: "
            f"{named})")
    return classes[key]


#: Clearance from the Lambert cone tip, where longitude is singular.
#: Polar stereographic is regular through its hemisphere's pole; the
#: forcing and static windows keep periodic and reflected pole donors.
#: The geometric predicate below also identifies those valid polar caps.
POLE_CLEARANCE_CELLS = 2.0


def footprint_contains_pole(projection, nx: int, ny: int, dx_m: float,
                            margin_cells: float = POLE_CLEARANCE_CELLS
                            ) -> bool:
    """Does a root of ``nx`` x ``ny`` mass points at ``dx_m`` metres on
    ``projection`` contain (or come within ``margin_cells`` of) the
    projection pole?

    ONE expression of the geometry, because three readers depend on it
    agreeing with itself: the companion doors, which refuse a drawn or
    fitted footprint that reaches the pole and size a point request to
    stay clear of it (:mod:`woof.domain_wizard`); plan review, which
    refuses a hand-authored root with the same footprint
    (:func:`woof.experiment.review_root_footprint`); and
    ``tools/pole_blast_radius.py``, which sweeps it.  A door computing
    it one way and plan review another is how a configuration passes
    review and is refused by the door that prepares it.

    ``projection`` is any mapping carrying the six WPS keys
    (``map_proj``, ``ref_lat``, ``ref_lon``, ``truelat1``, ``truelat2``,
    ``stand_lon``).  Mercator never reaches a pole, so it is answered
    without building a grid.
    """

    if str(projection["map_proj"]).lower() == "mercator":
        return False
    grid = projection_class(projection["map_proj"])(
        ref_lat=float(projection["ref_lat"]),
        ref_lon=float(projection["ref_lon"]),
        truelat1=float(projection["truelat1"]),
        truelat2=float(projection["truelat2"]),
        stand_lon=float(projection["stand_lon"]),
        dx=float(dx_m), dy=float(dx_m),
        e_we=int(nx) + 1, e_sn=int(ny) + 1)
    pole_lat = 90.0 if float(projection["truelat1"]) >= 0.0 else -90.0
    px, py = (float(value) for value in
              grid.latlon_to_ij(pole_lat, float(projection["stand_lon"])))
    margin = float(margin_cells)
    return bool(0.5 - margin <= px <= grid.e_we - 0.5 + margin
                and 0.5 - margin <= py <= grid.e_sn - 0.5 + margin)


def footprint_longitude_span(projection, nx: int, ny: int,
                             dx_m: float) -> float:
    """Degrees of longitude a root of ``nx`` x ``ny`` mass points at
    ``dx_m`` metres on ``projection`` covers, counted without wrapping.

    A root that runs more than once around the globe measures more than
    360, which is the point: its grid holds the same ground twice, and
    the two copies are integrated apart.  Nothing about Mercator stops a
    root growing that wide, and a Lambert root reaches it before it
    reaches the pole: measured for the wizard's own Lambert cones at
    12 km, 2398 x 1918 at 5 N and 2178 x 1742 at 26 N already run past
    360 degrees while still clear of the pole.

    Walked along the corner-point perimeter one cell at a time and
    unwrapped step by step.  On a footprint that does not contain the
    projection pole (:func:`footprint_contains_pole`, asked first by
    every caller) longitude has no extremum inside the domain, so the
    edge carries the whole span; one cell is far below the half turn a
    step would need to be misread.
    """

    grid = projection_class(projection["map_proj"])(
        ref_lat=float(projection["ref_lat"]),
        ref_lon=float(projection["ref_lon"]),
        truelat1=float(projection["truelat1"]),
        truelat2=float(projection["truelat2"]),
        stand_lon=float(projection["stand_lon"]),
        dx=float(dx_m), dy=float(dx_m),
        e_we=int(nx) + 1, e_sn=int(ny) + 1)
    xs = np.arange(int(nx) + 1, dtype=np.float64) + 0.5
    ys = np.arange(int(ny) + 1, dtype=np.float64) + 0.5
    west, east, south, north = xs[0], xs[-1], ys[0], ys[-1]
    ring_x = np.concatenate((xs, np.full(ys.size - 1, east),
                             xs[::-1][1:], np.full(ys.size - 1, west)))
    ring_y = np.concatenate((np.full(xs.size, south), ys[1:],
                             np.full(xs.size - 1, north), ys[::-1][1:]))
    _, lon = grid.ij_to_latlon(ring_x, ring_y)
    steps = np.diff(np.asarray(lon, dtype=np.float64))
    steps = (steps + 180.0) % 360.0 - 180.0
    walked = np.concatenate(([0.0], np.cumsum(steps)))
    return float(walked.max() - walked.min())


def _parse_wps_namelist(path) -> dict:
    """A namelist.wps as one ``{key: [values]}`` table across its groups.

    Read by :func:`woof.fortran_namelist.parse_namelist`, the reader every
    namelist door shares; this view only flattens the groups (a later group
    wins a key both declare, as before).  The line-at-a-time reader that
    stood here split ``e_we = 100, e_sn = 80,`` into e_we = [100,
    'e_sn = 80'], never expanded ``2*'...'``, and returned an unquoted
    path's value while WPS itself stops the group at its first '/'.
    """
    values: dict[str, list] = {}
    for table in parse_namelist(path).values():
        values.update(table)
    return values


def _finite_spacing(value, key: str, path) -> float:
    """One namelist grid spacing, refused as a sentence if it is not one."""
    spacing = float(value)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(
            f"{path}: &geogrid/{key} = {value!r} must be a positive, "
            f"finite grid spacing in metres.")
    return spacing


def grids_from_wps_namelist(path) -> list[ProjectedGrid]:
    """Build the projected grid for every domain of a WPS namelist.

    Reads &share ``max_dom`` and the &geogrid projection + nest layout keys;
    d01 uses ``dx``/``dy``/``ref_lat``/``ref_lon`` directly and each nest is
    placed with :meth:`ProjectedGrid.nest` (parent_start/ratio arithmetic).
    ``map_proj`` selects lambert/mercator/polar; for mercator a missing
    ``truelat2``/``stand_lon`` follows WPS semantics (unused by the math)
    and defaults to ``truelat1``/``ref_lon``.
    """
    v = _parse_wps_namelist(path)
    proj = str(v.get("map_proj", ["lambert"])[0]).lower()
    cls = projection_class(proj)
    max_dom = int(v.get("max_dom", [1])[0])
    from woof.wps_domain_ids import domain_ids_from_wps_text
    domain_ids_from_wps_text(Path(path).read_text(encoding="utf-8-sig"), max_dom)
    # Absent keys are a refusal that names them, not a KeyError traceback:
    # every door that reads the WPS twin (woof go --dry-run's geography
    # check, fetch-geog --config) turns ValueError into a sentence and
    # nothing else.
    needed = ["e_we", "e_sn", "dx", "dy", "ref_lat", "ref_lon", "truelat1"]
    if proj == "lambert":
        needed += ["truelat2", "stand_lon"]
    absent = [name for name in needed if name not in v]
    if absent:
        raise ValueError(
            f"{path}: &geogrid names no {', '.join(absent)}; a WPS namelist "
            f"declares {', '.join(needed)} for its grids.")
    e_we, e_sn = v["e_we"], v["e_sn"]
    # &share/max_dom and the &geogrid per-domain arrays are declared
    # independently in a namelist.wps, so nothing but this check stops
    # them disagreeing.  Without it the loop below indexed past the end
    # of whichever array was short and the reader got an IndexError
    # traceback -- and, because gfs_direct.main catches only
    # (ValueError, OSError), it escaped the door that turns refusals
    # into sentences.  Name every short key at once: fixing them one
    # traceback per edit is the slowest possible way to learn the shape.
    # Only the arrays the loop below will actually index.  A
    # single-domain namelist legitimately omits the nest-only keys --
    # `for n in range(1, max_dom)` never runs -- so requiring them at
    # max_dom = 1 would refuse valid files, which is how the first
    # version of this guard broke four contract fixtures.
    _required = [("e_we", e_we), ("e_sn", e_sn)]
    if max_dom > 1:
        _required += [(name, v.get(name, []))
                      for name in ("parent_id", "parent_grid_ratio",
                                   "i_parent_start", "j_parent_start")]
    _short = {name: len(values) for name, values in _required
              if len(values) < max_dom}
    if _short:
        listed = ", ".join(f"{name} has {count}"
                           for name, count in sorted(_short.items()))
        raise ValueError(
            f"{path}: &share/max_dom = {max_dom} declares {max_dom} "
            f"domains, but {listed} -- every &geogrid per-domain array "
            f"must carry one entry per domain.  Either give the missing "
            f"entries, or set max_dom to the number of domains you "
            f"actually described.")
    truelat1 = float(v["truelat1"][0])
    if proj == "lambert":
        truelat2 = float(v["truelat2"][0])
        stand_lon = float(v["stand_lon"][0])
    else:
        truelat2 = float(v.get("truelat2", [truelat1])[0])
        stand_lon = float(v.get("stand_lon", v["ref_lon"])[0])
    # Same guard as the experiment loader's dx: Fraction(inf) raises
    # OverflowError where Fraction(nan) raises ValueError, so without a
    # finiteness test one spelling of "not a number" is a sentence and
    # the other is a traceback.
    root_dx = Fraction(_finite_spacing(v["dx"][0], "dx", path))
    root_dy = Fraction(_finite_spacing(v["dy"][0], "dy", path))
    spacing_by_grid_id = {1: (root_dx, root_dy)}
    # &geogrid ref_x/ref_y name the CELL the reference lat/lon sits on,
    # and WPS defaults them to (e_we/2, e_sn/2) -- which is what the
    # constructor's known_x/known_y already default to.  Reading them was
    # the missing half: a namelist that moved the reference point off the
    # centre used to build the CENTRED grid here, silently, while the two
    # other doors refused it, so this reader was the one door that gave a
    # wrong answer instead of no answer.
    known_x = float(v["ref_x"][0]) if v.get("ref_x") else None
    known_y = float(v["ref_y"][0]) if v.get("ref_y") else None
    # &geogrid s_we/s_sn declare the domain's own start index, which is
    # WPS_WINDOW_START for every grid WPS and WRF describe, so a declared
    # start never translates a grid here.  The namelist importer books
    # that normalization for the user from the same declaration.
    grids: list[ProjectedGrid] = [
        cls(ref_lat=float(v["ref_lat"][0]),
            ref_lon=float(v["ref_lon"][0]),
            truelat1=truelat1, truelat2=truelat2, stand_lon=stand_lon,
            dx=float(v["dx"][0]), dy=float(v["dy"][0]),
            e_we=int(e_we[0]), e_sn=int(e_sn[0]),
            known_x=known_x, known_y=known_y)]
    for n in range(1, max_dom):
        parent_id = int(v["parent_id"][n])
        if not 1 <= parent_id <= n:
            raise ValueError(f"WPS slot {n + 1} requires an earlier parent slot, got {parent_id}")
        parent = grids[parent_id - 1]
        ratio = int(v["parent_grid_ratio"][n])
        parent_dx, parent_dy = spacing_by_grid_id[parent_id]
        child_dx, child_dy = parent_dx / ratio, parent_dy / ratio
        grids.append(parent.nest(int(v["i_parent_start"][n]),
                                 int(v["j_parent_start"][n]),
                                 ratio, int(e_we[n]), int(e_sn[n]),
                                 resolved_dx=float(child_dx),
                                 resolved_dy=float(child_dy)))
        spacing_by_grid_id[n + 1] = (child_dx, child_dy)
    return grids


def grids_from_projection_config(
        exp: "ExperimentConfig") -> list[ProjectedGrid]:
    """Build one registered projected grid per experiment domain.

    The root consumes :class:`woof.experiment.ProjectionConfig` and its
    resolved per-domain ``RunConfig`` dimensions.  Children are placed via
    :meth:`ProjectedGrid.nest`, using the experiment's parent id/start/ratio
    layout.  Consequently the config and WPS entry points share exactly the
    same projection and parent-child registration math.

    Domains are returned in ``exp.domains`` order (the validated
    parent-before-child order), not indexed by ``grid_id``.
    """
    projection = exp.projection
    if projection is None:
        raise ValueError(
            f"experiment {exp.name!r} has no ProjectionConfig; "
            "a real projected grid requires a [projection] table")
    cls = projection_class(projection.map_proj)

    grids: list[ProjectedGrid] = []
    by_id: dict[int, ProjectedGrid] = {}
    for domain in exp.domains:
        cfg = domain.run
        if domain.parent_id == 0:
            grid = cls(
                ref_lat=projection.ref_lat, ref_lon=projection.ref_lon,
                truelat1=projection.truelat1,
                truelat2=projection.truelat2,
                stand_lon=projection.stand_lon,
                dx=cfg.dx, dy=cfg.dy, e_we=cfg.nx + 1,
                e_sn=cfg.ny + 1)
        else:
            try:
                parent = by_id[domain.parent_id]
            except KeyError as exc:
                raise ValueError(
                    f"domain {domain.grid_id} names parent "
                    f"{domain.parent_id}, which does not precede it") from exc
            grid = parent.nest(
                domain.i_parent_start, domain.j_parent_start,
                domain.parent_grid_ratio, cfg.nx + 1, cfg.ny + 1,
                resolved_dx=cfg.dx, resolved_dy=cfg.dy)

        expected = (cfg.nx, cfg.ny, cfg.dx, cfg.dy)
        actual = (grid.e_we - 1, grid.e_sn - 1, grid.dx, grid.dy)
        if actual != expected:
            raise ValueError(
                f"domain {domain.grid_id} grid layout resolves to {actual}, "
                f"but its RunConfig declares {expected}")
        grids.append(grid)
        by_id[domain.grid_id] = grid
    return grids

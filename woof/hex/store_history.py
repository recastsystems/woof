"""The history fields a run writes because it is kept as a store (and so drawn on the globe), as table rows.

A forecast kept as a store (the forecast door's ``--store``, the default, or a run later taken by ``woof hex
globe``) is drawn from what its history frames hold, and only from that. The products of the globe need a few
model fields that a forecast's default history does not carry. Each such field is a row here: the MPAS-physics
route's Registry name, the ArWen-physics route's own name for it (or none, with the reason), and what reads it.
The forecast door sets ``WOOF_HEX_STORE_HISTORY`` from ``--store`` and both routes read the rows from here; a run
kept as no store (``--no-store``) writes only the rows every run's own maps read (``always``: accumulated snow and
graupel).

THE BREAKAGE THIS PREVENTS (25 Nov 2026, the 18Z 6 h card run for the globe): its history held no ``cldfrac`` and
no ``cldfrac_bl``. MPAS-A's default output stream lists neither (``cldfrac_bl`` is in its restart stream,
``cldfrac`` in ``da_state``), so the store's cloud layers could only read hydrometeors, and the globe showed low,
middle and high cloud as 0 or 100 % (cloud or no cloud), not the model's cloud fraction.

What is not a row here, and why:

* ``--uh-layers`` (the 0-1/0-2/0-3 km updraft helicity maxima): a computation, one kernel a step, not a field the
  model already holds; it stays a door option (``woof.hex.uh_layers``).
* ``qc_bl``, ``qi_bl`` (MYNN's subgrid cloud water and ice): the globe's cloud cover reads the fractions; the store
  keeps them when a history carries them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

#: Set by the forecast door: "1" when the run is kept as a store, "0" when it is not.
ENV = "WOOF_HEX_STORE_HISTORY"


@dataclass(frozen=True)
class StoreHistoryRow:
    field: str
    #: The ArWen-physics route's name for the field it publishes in history under ``field``, or None.
    arwen: str | None
    #: Why the ArWen-physics route writes none, when ``arwen`` is None.
    arwen_none: str | None
    reads: str
    #: Written by every run, kept as a store or not: the run's own maps read it.
    always: bool = False


STORE_HISTORY_ROWS: tuple[StoreHistoryRow, ...] = (
    StoreHistoryRow(
        "cldfrac", None,
        "not in this route's default history: the engine's radiation holds its cloud fraction (CLDFRA, diag/cldfra) "
        "at every step boundary and the route writes it on request (--history-field cldfrac, ARWEN_HISTORY_FIELDS), "
        "but a kept store's frames stay as they were (one more 3-D field a frame, about 10 % of a 127-level frame)",
        "the radiation scheme's horizontal cloud fraction on model levels (diag_physics; MPAS Registry.xml "
        "lists it in da_state only): the globe's cloud cover from the model's own cloud, not from hydrometeors"),
    StoreHistoryRow(
        "cldfrac_bl", "cldfra_bl", None,
        "the MYNN boundary layer's subgrid cloud fraction (diag_physics, package bl_mynn_in; restart stream only "
        "in MPAS-A): the converter's CLDFRA_BL, the cloud-cover layers of the globe. A run whose boundary layer "
        "is not MYNN has none (no package, structural absence), and writes none"),
    StoreHistoryRow(
        "swdnb", "swdown", None,
        "all-sky downward surface shortwave: the solar-irradiance products. Already in both routes' default "
        "history; the row keeps it there for a kept store"),
    # THE BREAKAGE THE TWO SNOW ROWS PREVENT (woof hex 0.7.13, a December run over snow on the default suite):
    # MPAS-A's default output stream lists the accumulated rain and neither the accumulated snow nor the accumulated
    # graupel, so a run kept as no store could draw no snowfall map, one kept as a store counted no graupel in it, and
    # neither could be made afterwards.
    StoreHistoryRow(
        "snownc", "snownc", None,
        "accumulated grid-scale snow and ice (mm of water): the snowfall maps. The WOOF-ArWen-physics route's surface "
        "accumulators hold it already", always=True),
    StoreHistoryRow(
        "graupelnc", "graupelnc", None,
        "accumulated grid-scale graupel (mm of water): with the snow, the frozen water of a rain-snow mix in the 10:1 "
        "and Kuchera maps, and the sleet of an interval that ends in rain or freezing rain on the 10:1 map. The "
        "WOOF-ArWen-physics route's surface accumulators hold it already. A microphysics without graupel allocates none, "
        "and writes none", always=True),
)


#: What a GRIB2 file (``--grib2``) reads of the surface and no MPAS-A default output lists, on every run of either route.
#: THE BREAKAGE THIS PREVENTS (0.7.13): neither route's history held the friction velocity, the vegetation type or the
#: annual bounds of the vegetation fraction, so a GRIB2 file left those four out and, with no friction velocity to
#: derive them from, the gust and the boundary layer height as well. The MPAS suites wrote the downward shortwave for a
#: run kept as a store and for no other.
SURFACE_HISTORY_FIELDS = ("swdnb", "ust", "ivgtyp", "shdmin", "shdmax")
#: Of these, what a run never changes: the ArWen-physics route writes them, and ``vegfra``, from the start file.
VEGETATION_FIELDS = ("ivgtyp", "vegfra", "shdmin", "shdmax")
#: The gfs_v17 suite's own land state, in its start file beside the init: our name, its name, scale to our unit.
GFS_V17_VEGETATION = (("ivgtyp", "gfs_vtype", 1.0), ("vegfra", "gfs_vfrac", 100.0),
                      ("shdmin", "gfs_shdmin", 100.0), ("shdmax", "gfs_shdmax", 100.0))


#: Set by the forecast door from ``--history-field`` on the ArWen-physics route: the names, comma separated.
HISTORY_FIELDS_ENV = "WOOF_HEX_HISTORY_FIELDS"


@dataclass(frozen=True)
class ArwenHistoryField:
    field: str
    #: The engine's own name for the array the route writes under ``field``.
    native: str
    #: What holds it, and when a run has none (the run is then refused by name at its first history frame).
    source: str


#: The fields ``--history-field`` adds to the ArWen-physics route's history: a name that is not a row is refused by the
#: door. THE BREAKAGE THIS PREVENTS (the 20 km, 127-level tempo_edmf globe of 25 Nov 2026): --history-field was
#: refused on this route, so its globe had no cloud fraction and showed cloud as Simulated IR only.
ARWEN_HISTORY_FIELDS: tuple[ArwenHistoryField, ...] = (
    ArwenHistoryField(
        "cldfrac", "cldfra",
        "the radiation's cloud fraction on model levels (the engine driver's held CLDFRA, filled on every radiation "
        "call; for tempo_edmf the Xu-Randall fraction RRTMGP radiates through). Zero before the first radiation call, "
        "as WRF's CLDFRA and this route's olr are, so a cold start's first frame holds zeros. A radiation scheme that "
        "publishes none is refused at the first frame"),
    ArwenHistoryField(
        "cldfrac_bl", "cldfra_bl",
        "the MYNN boundary layer's subgrid cloud fraction (a kept store writes it already); refused for any other "
        "boundary layer"),
    ArwenHistoryField(
        "swdnb", "swdown",
        "all-sky downward shortwave at the surface: this route's own swdown, written again under MPAS's name (the "
        "same words); zero before the first radiation call. A frame with no swdown is refused"),
    ArwenHistoryField(
        "snownc", "snownc",
        "accumulated grid-scale snow: already in every frame of this route (its surface accumulators); on request "
        "the frame is checked to carry it, and a microphysics that accumulates none is refused"),
)

#: The requested fields a frame carries under another name: MPAS name -> this route's name (the same array).
ARWEN_ALIASES = {row.field: row.native for row in ARWEN_HISTORY_FIELDS
                 if row.field != row.native and not row.field.startswith("cldfrac")}


def arwen_field_names() -> tuple[str, ...]:
    return tuple(row.field for row in ARWEN_HISTORY_FIELDS)


def arwen_history_refusal(names) -> str | None:
    """The door's sentence for ``--history-field`` names the ArWen-physics route cannot write, else None."""

    unknown = [name for name in names if name not in arwen_field_names()]
    if not unknown:
        return None
    return (f"--history-field {', '.join(unknown)}: the WOOF-ArWen-physics route writes only "
            f"{', '.join(arwen_field_names())} on request (woof.hex.store_history.ARWEN_HISTORY_FIELDS); other "
            "Registry fields are added on the MPAS-physics route")


def arwen_suite_refusal(names, suite, overrides) -> str | None:
    """The door's sentence when ``cldfrac_bl`` is asked of a named suite whose boundary layer holds no native subgrid
    cloud fraction, else None. Only a suite named with no PBL override is judged here; anything else is judged at the
    first frame (cuda_suite_physics_v841), as before.
    THE BREAKAGE THIS PREVENTS (demo wheel, 27 Nov 2026): --history-field cldfrac_bl on tempo_edmf (SA-TKE-EDMF) was
    refused only at the first history frame, after the init and the first steps had run on every card."""

    if "cldfrac_bl" not in list(names or ()) or not suite:
        return None
    if any(str(text).split("=", 1)[0].strip() in ("config_pbl_scheme", "bl_pbl_physics", "pbl_scheme")
           for text in (overrides or ())):
        return None
    from .physics_suites import suite_selectors
    from .producer_cloud import PBL_CLOUD_AUTHORITY
    try:
        pbl = dict(suite_selectors(suite)).get("config_pbl_scheme")
    except Exception:
        return None
    if pbl is None or PBL_CLOUD_AUTHORITY.get(pbl) == "native_mynn":
        return None
    return (f"--history-field cldfrac_bl: suite {suite!r} runs the boundary layer {pbl!r}, which holds no native "
            "subgrid cloud fraction (MYNN's alone); ask for cldfrac, the radiation's cloud fraction")


def arwen_requested_fields() -> tuple[str, ...]:
    """The ``--history-field`` names this ArWen-physics run asked for (none when the door set none)."""

    return tuple(name for name in os.environ.get(HISTORY_FIELDS_ENV, "").split(",") if name)


def require_requested(written, where: str) -> None:
    """Refuse a history frame that lacks a field ``--history-field`` asked for, by name: a requested field is written
    or the run stops, never silently left out. A requested field this route holds under its own name
    (:data:`ARWEN_ALIASES`) is added to ``written`` under the asked-for name first, the same array."""

    for name in arwen_requested_fields():
        native = ARWEN_ALIASES.get(name)
        if native is not None and name not in written and native in written:
            written[name] = written[native]
    missing = [name for name in arwen_requested_fields() if name not in written]
    if missing:
        raise ValueError(f"--history-field {', '.join(missing)}: {where} carries none; this run of the WOOF-ArWen-physics "
                         "route does not produce it (cloud fraction: the deferred history capture of the column-suite "
                         "backend writes it; swdnb: the frame's swdown; snownc: the microphysics' snow accumulator)")


def requested() -> bool:
    """Whether this run is kept as a store (the forecast door said so)."""

    return os.environ.get(ENV, "0") == "1"


def mpas_fields() -> tuple[str, ...]:
    """The MPAS Registry names the default output stream adds: every row for a kept store, else the rows every
    run writes (``always``), and the surface fields a GRIB2 file reads. A name the run's Registry does not allocate
    (``cldfrac_bl`` without MYNN) is left out by the stream writer."""

    rows = (row.field for row in STORE_HISTORY_ROWS if row.always or requested())
    return tuple(dict.fromkeys((*rows, *SURFACE_HISTORY_FIELDS)))


def arwen_cloud_fields() -> tuple[str, ...]:
    """The public names of the native cloud fields the ArWen-physics route writes for a kept store."""

    return tuple(row.field for row in STORE_HISTORY_ROWS if row.arwen and row.field.startswith("cldfrac")) \
        if requested() else ()

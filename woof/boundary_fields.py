"""External scalar forcing selected by the implemented WRF operations.

WRF v4.6.1 solve_em.F:2803-2839,2904-2930: water vapour is specified;
supplied aerosols are specified when aer_init_opt > 0. Other scalar
moments retain flow-dependent boundaries unless have_bcs_scalar is set.

ANALYSED HYDROMETEORS ON THE ROOT'S SPECIFIED BOUNDARY.  WRF carries the
other moist species on a specified domain only under ``have_bcs_moist``
(WRF v4.7.1 dyn_em/solve_em.F:2265-2267 relax and spec, :2346 no
flow-dependent boundary, :4701-4703 spec_bdy_final), whose Registry
default is off (Registry/Registry.EM_COMMON:2979), and stock real.exe
writes water vapour only (main/real_em.F:956, :1156, :1374).  WOOF-ArWen does
not take that default where the source publishes the hydrometeors: a
flow-dependent boundary has zero inflow, so an analysed cloud or snow
field drains out of the domain and is never resupplied (a HRRR-forced
two-hour winter case kept 1.0 million t of snow over its inner domain
against the 3.1 in HRRR's own analysis).  Which masses a source publishes
on EVERY forcing frame is a fact of its table row: the canonical
hydrometeor fields its mapping declares (:func:`mapping_boundary_species`)
or, for a native route whose inventory lives in its decoder, the row's
``boundary_species`` column (:func:`source_boundary_species`).  A source
that publishes none keeps water vapour only, byte for byte.

THE NUMBER MOMENTS AT THE RING.  WRF's ``have_bcs_scalar``
(solve_em.F:2812-2815, :2912-2917) specifies every scalar.  Here the ring
carries exactly the number moments the cold start seeds from the masses it
carries (:data:`COLD_START_SEEDED_NUMBERS`: real.exe's make_RainNumber and
make_IceNumber on mp=8, mp=28 and mp=29, and make_DropletNumber on mp=28 and
mp=29), taken
from the same forcing frame.  Every forcing frame is initialized through
the same cold start as the start time, so the ring's number is the one
the rule gives its own analysed mass, and the ring's sizes are the start
state's sizes.  Left flow-dependent the ring would bring the analysed
mass in with zero number, and Thompson's entry block would size it at its
limits (2.5 mm rain, drizzle-sized droplets).  Morrison (mp=10) joins
them through the handover closure (:mod:`woof.ingest.handover_numbers`):
real.exe seeds no Morrison number, and a flow-dependent Morrison ring
brought the analysed mass in at N = 0, which Morrison sizes at its slope
limit (2.8 mm rain, 2 mm snow and graupel): 469-518 such columns per hour
in a hex-forced 3 km child's outer rows, drawn as 40-55 dBZ edge bands.
TEMPO (mp=900) is Thompson's successor with the same three moments and the
same entry bounds, and real.exe seeds nothing for it (WRF v4.8.0
module_initialize_real.F:4808-4812 names THOMPSON, THOMPSONAERO and RCON):
its start and its ring take Thompson's three seeds
(:data:`HANDOVER_SEEDED_NUMBERS`).  So do Thompson graupel-hail (mp=38),
which the same block leaves out, and P3 (mp=50 to 53) and ISHMAEL (mp=55),
which hold a mass at N = 0 at their largest particle.
Exact mode (correct-mode key hydrometeor_handover_numbers off) and a strict
WRF process keep real.exe's flow-dependent rings for all of them.  A
scheme whose cold start seeds no number (WSM6, WDM6, NSSL, Milbrandt-Yau)
keeps its numbers flow-dependent, which is the zero the start state
gives them too.  NSSL numbers its start's masses at its first step, and the
start frame's echo takes those numbers without writing them
(:func:`woof.core.state_reflectivity._nssl_first_frame`).
"""
from __future__ import annotations

from typing import Mapping


AEROSOL_BOUNDARY_FIELDS = ("nwfa", "nifa")

#: The analysed hydrometeor masses a source may publish on its forcing
#: frames, by state name, in WRF's moist-array order.
BOUNDARY_HYDROMETEOR_MASSES = ("qc", "qr", "qi", "qs", "qg")

#: The number moments a Thompson cold start seeds from a carried mass, per
#: scheme: (mass, number) in the order the closure runs.  WRF v4.7.1
#: dyn_em/module_initialize_real.F:4801-4852 names THOMPSON, THOMPSONAERO
#: and RCON_MP_SCHEME and seeds every number the package carries
#: (make_DropletNumber where P_QNC exists, so not on THOMPSON;
#: make_RainNumber and make_IceNumber on all three).  RCON (mp=29) is
#: aerosol-aware Thompson with a lognormal cloud: the same three numbers,
#: the same make_ functions, and rain and ice entry blocks word for word
#: Thompson's (module_mp_rcon.F:1895-1948).  Until 3.0.17 its row was
#: missing, so an RCON start and ring brought every cloud, rain and ice mass
#: in with no number.  The cold-start closure in :mod:`woof.ingest.real`
#: reads its pairs from here, so the ring and the start state cannot seed
#: different moments.
COLD_START_SEEDED_NUMBERS = {
    8: (("qr", "nr"), ("qi", "ni")),
    28: (("qc", "nc"), ("qr", "nr"), ("qi", "ni")),
    29: (("qc", "nc"), ("qr", "nr"), ("qi", "ni")),
}

#: The same pairs for a scheme real.exe seeds no number for, seeded under
#: correct-mode finding HN1 (:func:`woof.ingest.handover_numbers.
#: closure_active`) only.  TEMPO: a cloud, rain or ice mass that arrived with
#: no number was sized by TEMPO's first call at its limits (droplets at
#: twice D0r, 100 um, which rain out; 1 mm rain; 5 um ice).  NOAA's TEMPO
#: driver closes the same three before TEMPO's first call, with TEMPO's own
#: copies of these relations (ccpp-physics 8b1a00854f mp_tempo_init:
#: calc_cloud_number, calc_rain_number, calc_ice_number).
#: Thompson graupel-hail (38) is aerosol-aware Thompson with graupel number
#: and volume added: the same module, the same make_ functions, the same
#: limits on its first call (module_mp_thompson.F entry block).
#: P3 (50 to 53) and ISHMAEL (55) have no rule at all for a mass without a
#: number: they hold it at their largest particle, 48.8 mg of ice in P3 and
#: 5 mm rain.  A P3 start from HRRR masses alone (6 May 2024 21Z) drew 37,569
#: cells above 50 dBZ and 71 dBZ at its first frame; 179 and 55 dBZ with these.
#: The mass a convection scheme feeds them in every step takes the same
#: relations (:mod:`woof.core.fed_numbers`).
HANDOVER_SEEDED_NUMBERS = {
    38: (("qc", "nc"), ("qr", "nr"), ("qi", "ni")),
    50: (("qr", "nr"), ("qi", "ni")),
    51: (("qc", "nc"), ("qr", "nr"), ("qi", "ni")),
    52: (("qc", "nc"), ("qr", "nr"), ("qi", "ni")),
    53: (("qc", "nc"), ("qr", "nr"), ("qi", "ni")),
    55: (("qr", "nr"), ("qi", "ni")),
    900: (("qc", "nc"), ("qr", "nr"), ("qi", "ni")),
}


#: The graupel moments of such a scheme, number then volume, beside ``qg``.
#: HRRR and the other packaged analyses hold neither.  TEMPO's first call gives a graupel mass
#: that has neither a 5 mm median size whatever its mass, so the trace graupel
#: of an HRRR winter stratus drew 10 mm hail and more over 15 % of a 3 km Ohio
#: Valley domain in the first hour (2 % with these); on the ring it is never
#: asked, and at 4 h 214 edge cells held such stones, up to 26 mm (24, 11 mm).
#: Graupel-hail's (38) first call works with one 1.5 mm median size for such a
#: mass, writes no number back, and so ends at the scheme's largest, 25.4 mm
#: at 800 kg m^-3: one-inch hail wherever the analysis has graupel, its
#: traces included.
#: :func:`woof.ingest.handover_numbers.graupel_moments` gives both, each
#: scheme's by its own relation.
HANDOVER_GRAUPEL_MOMENTS = {38: ("ng", "qvolg"), 900: ("ng", "volg")}


#: The release from which each scheme's start and specified ring carry the
#: numbers seeded from their analysed masses.  A preparation made before it
#: holds the masses alone on its ring (and none of those numbers at its
#: start): its inventory is admitted as known
#: (:func:`admissible_boundary_inventory`), and a forecast that STARTS on it
#: is refused with the command that prepares it again
#: (:func:`woof.prepared_single_domain_forecast.refuse_ring_without_numbers`),
#: while a resume keeps the boundary its checkpoint ran on.
RING_NUMBERS_SINCE = {
    **dict.fromkeys(HANDOVER_SEEDED_NUMBERS, "3.0.16"),
    29: "3.0.17",
}


def graupel_volume_field(mp_physics) -> str | None:
    """The state name of the graupel volume such a scheme carries, or None."""
    moments = HANDOVER_GRAUPEL_MOMENTS.get(int(mp_physics or 0))
    return moments[1] if moments else None


def handover_graupel_moments(cfg) -> tuple[str, ...]:
    """The graupel number and volume ``cfg``'s start and ring seed from qg."""
    moments = HANDOVER_GRAUPEL_MOMENTS.get(
        int(getattr(cfg, "mp_physics", 0) or 0), ())
    if not moments:
        return ()
    from woof.ingest.handover_numbers import closure_active
    from woof.core.tempo_profile import is_gfs_v17
    return moments if closure_active(cfg) and not is_gfs_v17(cfg) else ()


def cold_start_number_pairs(cfg) -> tuple[tuple[str, str], ...]:
    """The (mass, number) pairs ``cfg``'s cold start seeds, in closure order.

    real.exe's own rows (:data:`COLD_START_SEEDED_NUMBERS`) hold in every
    mode; :data:`HANDOVER_SEEDED_NUMBERS` only where HN1 is on, and only for
    the numbers the scheme carries (``tempo_profile = "gfs_v17"`` has no
    prognostic droplet number).  Morrison's closure is its own
    (:mod:`woof.ingest.handover_numbers`), so it is not a row here.
    """
    mp = int(getattr(cfg, "mp_physics", 0) or 0)
    if mp in COLD_START_SEEDED_NUMBERS:
        return COLD_START_SEEDED_NUMBERS[mp]
    if mp not in HANDOVER_SEEDED_NUMBERS:
        return ()
    from woof.ingest.handover_numbers import closure_active
    if not closure_active(cfg):
        return ()
    from woof.core.tempo_profile import GFS_V17_ABSENT, is_gfs_v17
    absent = GFS_V17_ABSENT if is_gfs_v17(cfg) else ()
    return tuple((mass, number) for mass, number
                 in HANDOVER_SEEDED_NUMBERS[mp] if number not in absent)


#: The supplied boundary scalars WRF carries in its ``scalar`` array rather
#: than ``moist``.  WRF's end-of-step ``spec_bdy_final`` forces a
#: scalar-array species back onto its boundary value only on a NESTED domain
#: (solve_em.F ``scalar_species_bdy_loop_3``).  On a SPECIFIED domain its
#: ring moves by the boundary tendency alone (``spec_bdy_scalar``), which the
#: RK scalar update integrates onto the table.  Water vapour and the
#: hydrometeor masses are moist-array species and are forced back on both
#: kinds of domain.  The seeded number moments are scalar-array species.
SCALAR_ARRAY_BOUNDARY_FIELDS = (*AEROSOL_BOUNDARY_FIELDS, "nc", "nr", "ni", "qke_adv")

def scalar_array_boundary_fields(cfg):
    """Active WRF scalar package fields, with the hail package extension."""
    return SCALAR_ARRAY_BOUNDARY_FIELDS + HANDOVER_GRAUPEL_MOMENTS.get(
        int(getattr(cfg, "mp_physics", 0)), ())

#: The supplied scalars whose specified-domain lateral tendency is captured
#: once per model step into a held full-domain array
#: (``lbc_<name>_held``).  The hydrometeor masses and their numbers are not
#: among them: their tendency is recomputed on every RK stage from the
#: time-t copy and the time-t mass, which is the same number, and holds no
#: full-domain array per species.
HELD_BOUNDARY_FIELDS = ("qv", *AEROSOL_BOUNDARY_FIELDS)


def vapour_only_ring(cfg) -> bool:
    """Whether a specified root's edges hold water vapour alone, as wrf.exe's do by default.

    Strict numerics computes what wrf.exe computes for the same namelist,
    fed this run's wrfinput and wrfbdy.  No namelist this port reads sets
    ``have_bcs_moist`` or ``have_bcs_scalar``, so both are WRF's default
    .false. (Registry.EM_COMMON:2997): wrf.exe relaxes and specifies water
    vapour alone (dyn_em/solve_em.F:2312-2331), and every other moist
    species and scalar takes flow_dep_bdy on the outer row (solve_em.F:
    2498-2500, :3077-3093; share/module_bc.F:2388: zero where the wind
    comes in, the first interior row where it leaves), whatever hydrometeor
    arrays the wrfbdy file carries (woof.wrf_direct writes them).  Those
    species then take the path of a source that publishes none.  The fast
    numerics keep the analysed hydrometeors on the ring (module docstring).
    """
    from woof import numerics
    return bool(getattr(cfg, "specified", False) and not getattr(cfg, "nested", False)
                and numerics.peek() == "strict")


def ring_scalar_names(cfg, names) -> tuple[str, ...]:
    """``names``, the supplied boundary scalars a specified root's step relaxes
    and specifies, less the hydrometeors and their moments where
    :func:`vapour_only_ring` holds."""
    names = tuple(names)
    if not vapour_only_ring(cfg):
        return names
    return tuple(name for name in names if name in HELD_BOUNDARY_FIELDS)


def _carried_masses(cfg, species) -> tuple[str, ...]:
    """The masses in ``species`` that ``cfg``'s state allocates, in order."""
    wanted = {str(name).lower() for name in species}
    unknown = sorted(wanted - set(BOUNDARY_HYDROMETEOR_MASSES))
    if unknown:
        raise ValueError(
            f"boundary hydrometeor species {unknown} are not among "
            f"{BOUNDARY_HYDROMETEOR_MASSES}")
    if not wanted:
        return ()
    from woof.core.device_inventory import state_array_shapes

    allocated = state_array_shapes(cfg)
    return tuple(name for name in BOUNDARY_HYDROMETEOR_MASSES
                 if name in wanted and name in allocated)


def boundary_hydrometeor_fields(cfg, species) -> tuple[str, ...]:
    """Masses ``species`` supplies that the scheme carries, then their numbers.

    ``species`` is what the SOURCE publishes on every forcing frame; the
    result is what the root's specified boundary carries for ``cfg``.
    """
    if not getattr(cfg, "moist", False) or not getattr(cfg, "specified", True):
        return ()
    masses = _carried_masses(cfg, species)
    # The seeded numbers: real.exe's Thompson rows, TEMPO's and
    # graupel-hail's, and the Morrison handover closure (woof.ingest.handover_numbers), so a ring
    # that brings a mass in brings its number too.
    from woof.ingest.handover_numbers import handover_number_pairs
    numbers = tuple(
        number for mass, number in handover_number_pairs(
            int(getattr(cfg, "mp_physics", 0)), cfg)
        if mass in masses)
    if "qg" in masses:
        # The graupel volume rides with its number.
        numbers += tuple(name for name in handover_graupel_moments(cfg)
                         if name not in numbers)
    return (*masses, *numbers)


def tempo_analyzed_aerosol_boundaries(cfg) -> bool:
    """TEMPO under use_rap_aero_icbc: nwfa/nifa ride every boundary frame.

    The analysis's QNWFA/QNIFA are installed on each forcing frame by the
    shared number install (woof.ingest.wrfinput active_moisture_inventory),
    and the request is WRF's analyzed IC/BC promise.  Named breakage
    without it: the switch was refused for TEMPO, and admitting it alone
    would have let boundaries hold the initial aerosol while the run
    claimed analyzed boundaries.  Off (every GFS-started TEMPO run), the
    inventory is exactly what it was.
    """
    return (int(getattr(cfg, "mp_physics", 0) or 0) == 900
            and bool(getattr(cfg, "use_rap_aero_icbc", False)))


def external_scalar_fields(cfg, *, aerosol_from_input: bool | None = None,
                           boundary_species=()):
    """Ordered scalar inventory, with an optional resolved ingest decision.

    The decision records whether initialization actually read aerosols. It
    must not be inferred from their values: a supplied zero is still data.
    ``boundary_species`` names the analysed hydrometeor masses the source
    published on this forcing frame and the initializer installed; the
    default, none, is water vapour only.
    """
    if not cfg.moist:
        return ()
    if aerosol_from_input is None:
        aerosol_from_input = (
            int(getattr(cfg, "aer_init_opt", 0)) > 0
            or getattr(cfg, "mp28_aerosol_source", "auto") == "climatology")
    hydrometeors = boundary_hydrometeor_fields(cfg, boundary_species)
    if int(cfg.mp_physics) in (28, 38) and aerosol_from_input:
        return ("qv", *hydrometeors, *AEROSOL_BOUNDARY_FIELDS)
    if tempo_analyzed_aerosol_boundaries(cfg):
        return ("qv", *hydrometeors, *AEROSOL_BOUNDARY_FIELDS)
    from woof.core.chem_mp_coupling import source_number_fields
    composition = source_number_fields(cfg) if int(cfg.mp_physics) == 28 else ()
    return ("qv", *hydrometeors, *composition)


def potential_external_scalar_fields(cfg, *, boundary_species=()):
    """Cold pricing includes an auto-resolved aerosol dataset, if available.

    No filesystem probe or dataset read is performed by the estimator. An
    auto selection which falls back to synthetic profiles conservatively
    retains the two possible aerosol rows in its allowance.
    ``boundary_species`` is the source's published hydrometeor inventory
    (:func:`source_boundary_species`); a caller that does not know the
    source prices water vapour and aerosol only.
    """
    return external_scalar_fields(
        cfg, aerosol_from_input=(
            int(getattr(cfg, "aer_init_opt", 0)) > 0
            or getattr(cfg, "mp28_aerosol_source", "auto") != "synthetic"),
        boundary_species=boundary_species)


def admissible_boundary_inventory(cfg, scalars) -> bool:
    """Whether a sealed boundary table's scalar inventory fits ``cfg``.

    Dry dynamics carry no scalars. A moist cache carries water vapour and
    can carry the scheme's analysed masses with their seeded number moments.
    The inventory is order-free.
    """
    scalars = tuple(scalars)
    if not getattr(cfg, "moist", True):
        return not scalars
    rest = set(scalars)
    if len(rest) != len(scalars) or "qv" not in rest:
        return False
    rest.discard("qv")
    if "qke_adv" in rest:
        if not (int(getattr(cfg, "bl_pbl_physics", 0)) == 5
                and getattr(cfg, "bl_mynn_tkeadvect", False)):
            return False
        rest.discard("qke_adv")
    aerosol = rest & set(AEROSOL_BOUNDARY_FIELDS)
    if aerosol and int(getattr(cfg, "mp_physics", 0)) not in (28, 38)             and not tempo_analyzed_aerosol_boundaries(cfg):
        return False
    if aerosol and aerosol != set(AEROSOL_BOUNDARY_FIELDS):
        from woof.core.chem_mp_coupling import source_number_fields
        if aerosol != set(source_number_fields(cfg)):
            return False
    rest -= aerosol
    # The chem rows a data-store source fills on every forcing frame
    # (WRF-Chem have_bcs_chem, woof.chem_source_init.chem_boundary_fields):
    # exactly those, so a table sealed before the source was enabled (or
    # with another one) is refused rather than run on default inflow.
    from woof.state_serialization_contract import CHEM_STATE_PREFIX
    carried_chem = {name for name in rest if name.startswith(CHEM_STATE_PREFIX)}
    expected_chem: set = set()
    if getattr(cfg, "chem_sets", ""):
        from woof.chem_source_init import chem_boundary_fields
        from woof.chem_table import load as load_chem_table
        try:
            expected_chem = set(chem_boundary_fields(load_chem_table(cfg), cfg))
        except (AttributeError, TypeError, ValueError):
            return False
    if carried_chem != expected_chem:
        return False
    rest -= carried_chem
    masses = tuple(name for name in BOUNDARY_HYDROMETEOR_MASSES
                   if name in rest)
    try:
        expected = boundary_hydrometeor_fields(cfg, masses)
    except (AttributeError, TypeError, ValueError):
        return False
    # Such a scheme's ring sealed before its RING_NUMBERS_SINCE release holds
    # the masses alone: a known inventory, refused by name where a forecast
    # starts on it
    # (woof.prepared_single_domain_forecast.refuse_ring_without_numbers).
    return set(expected) == rest or (
        int(getattr(cfg, "mp_physics", 0)) in RING_NUMBERS_SINCE
        and set(masses) == rest)


def mapping_boundary_species(mapping: Mapping[str, object]) -> tuple[str, ...]:
    """The hydrometeor masses a mapping document declares, by state name.

    A declared canonical field is decoded from every frame the mapping
    reads, so the lateral boundary may carry it.  Read off the mapping's
    own ``fields`` table: adding a source that publishes hydrometeors is a
    mapping row, not a code path.
    """
    from woof.mapped_source import HYDROMETEOR_LEGACY_NAMES

    from woof.ingest.source_cloud import column_masses

    declared = mapping.get("fields") or {}
    names = {legacy.lower() for canonical, legacy
             in HYDROMETEOR_LEGACY_NAMES.items() if canonical in declared}
    # Published for the whole column, and placed by level on every frame.
    names.update(name.lower() for name in column_masses(declared))
    return tuple(name for name in BOUNDARY_HYDROMETEOR_MASSES
                 if name in names)


def sealed_boundary_species(intervals) -> tuple[str, ...] | None:
    """The hydrometeor masses a sealed boundary inventory carries.

    ``intervals`` is a prepared cache's retained interval rows, each
    naming the ``fields`` its tables hold (the header's
    ``metadata.lbc.intervals``).  A forecast door about to restore that
    cache prices what the cache holds rather than what its source's row
    says: a forecast from a user's own mapping runs as ``mapped``, a
    name whose row publishes nothing although its cache carries every
    mass the mapping declares, and a cache sealed before the boundary
    carried hydrometeors holds water vapour alone whatever its source
    publishes today.  ``None`` when no row names its fields, and the
    caller prices its source's row instead.
    """
    carried: set[str] = set()
    readable = False
    for row in intervals if isinstance(intervals, (list, tuple)) else ():
        fields = row.get("fields") if isinstance(row, Mapping) else None
        if isinstance(fields, (list, tuple)):
            readable = True
            carried.update(str(name).lower() for name in fields)
    if not readable:
        return None
    return tuple(name for name in BOUNDARY_HYDROMETEOR_MASSES
                 if name in carried)


def stale_boundary_species(cfg, published, carried, *,
                           analysed) -> tuple[str, ...]:
    """The analysed masses a sealed boundary lets drain out of the domain.

    ``published`` is what the cache's source publishes on every frame
    today (:func:`source_boundary_species`), ``carried`` what its sealed
    interval tables hold (:func:`sealed_boundary_species`), ``analysed``
    the masses its start state holds nonzero (:func:`analysed_start_species`).
    A fresh preparation for ``cfg`` carries :func:`boundary_hydrometeor_fields`
    of what is published; an analysed one among them that the sealed
    tables do not hold flows out through a boundary that never resupplies
    it.  Empty when nothing analysed drains: a cache whose source
    publishes none, whose scheme carries none of it, or whose start state
    holds none of what its boundary lacks.
    """
    expected = boundary_hydrometeor_fields(cfg, published)
    held = {str(name).lower() for name in (carried or ())}
    present = {str(name).lower() for name in (analysed or ())}
    return tuple(name for name in expected
                 if name in BOUNDARY_HYDROMETEOR_MASSES
                 and name not in held and name in present)


def analysed_start_species(metadata) -> tuple[str, ...]:
    """The hydrometeor masses a prepared cache's start state holds nonzero.

    Read off its initialization receipt
    (``metadata.hydrometeor_initialization.initialized_state_species``,
    one fingerprint per installed mass with its ``nonzero_count``).  A
    cache without the receipt names none.
    """
    receipt = (metadata or {}).get("hydrometeor_initialization")         if isinstance(metadata, Mapping) else None
    installed = (receipt.get("initialized_state_species")
                 if isinstance(receipt, Mapping) else None)
    if not isinstance(installed, Mapping):
        return ()
    nonzero = {str(name).lower() for name, fingerprint in installed.items()
               if isinstance(fingerprint, Mapping)
               and int(fingerprint.get("nonzero_count") or 0) > 0}
    return tuple(name for name in BOUNDARY_HYDROMETEOR_MASSES
                 if name in nonzero)


def stale_boundary_refusal(*, subject: str, source: str, lacking,
                           action: str) -> str:
    """The refusal for a prepared boundary sealed before it carried masses.

    WRF's real.exe writes water vapour only, and so did every preparation
    here until a source that publishes the hydrometeors carried them on
    the root's specified boundary (this module's docstring), or until its
    mapping declared them.  A cache sealed without them runs on a flow-dependent
    boundary for those masses, whose inflow is zero, so the analysed
    cloud and snow drain out of the domain's edges and are never
    resupplied (a HRRR-forced two-hour winter case kept 1.0 million t of
    snow over its inner domain against the 3.1 in HRRR's own analysis).
    That is the breakage the refusal prevents; ``action`` is how the
    caller's door re-prepares.
    """
    return (
        f"{subject} was sealed before its lateral boundary carried the "
        f"hydrometeors {source} publishes on every forcing frame "
        f"({', '.join(lacking)}): its boundary carries none of them, so "
        "the analysed cloud, rain, ice and snow drain out of the domain "
        f"edges and are never resupplied.  Re-prepare it: {action}")


def source_boundary_species(source) -> tuple[str, ...]:
    """The hydrometeor masses a registered source publishes on every frame.

    A row that names a packaged profile states it in that profile's
    mapping; a native row states it in its ``boundary_species`` column.
    A name the registry does not know (a met_em directory, a WRF input
    pair) publishes none here, so a cold estimate for it prices water
    vapour only.  A route that prepares from a mapping document it was
    handed rather than a registry name (a user's own mapping) passes the
    document itself, and its own ``fields`` table answers
    (:func:`mapping_boundary_species`), so every price reads the same
    table the initializer does.  A door about to restore a sealed cache
    passes the masses that cache carries (a tuple, from
    :func:`sealed_boundary_species`), which answer for themselves.
    """
    if isinstance(source, Mapping):
        return mapping_boundary_species(source)
    if isinstance(source, (tuple, list, frozenset, set)):
        carried = {str(name).lower() for name in source}
        return tuple(name for name in BOUNDARY_HYDROMETEOR_MASSES
                     if name in carried)
    if not source:
        return ()
    from woof.source_adapters import get_source_adapter

    try:
        adapter = get_source_adapter(str(source))
    except ValueError:
        return ()
    species = set(adapter.boundary_species)
    if adapter.packaged_profile is not None:
        import json

        from woof.source_authorities import packaged_authorities

        mapping = json.loads(packaged_authorities(
            adapter.packaged_profile)["mapping"].read_text(encoding="utf-8"))
        species.update(mapping_boundary_species(mapping))
    return tuple(name for name in BOUNDARY_HYDROMETEOR_MASSES
                 if name in species)

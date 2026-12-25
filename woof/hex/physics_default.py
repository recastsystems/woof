# Modified 2026-10-28: experimental HRRR-like profile and aerosol route support.
"""The physics a run takes when it names none: one rule, by the mesh's finest cell spacing, for every command.

MPAS physics is the default, on the command line and on the site (since 2026-10-25).  A run that names no physics
suite runs the MPAS route (``woof.hex.mpasphys``) with the set ``data/profiles/physics-default.v1.json`` gives for the
mesh's finest cell spacing: under 10 km the storm physics (``convection_permitting`` in correct mode with the
``hrrr-like-aerosol`` profile), at 10 km and coarser plain ``convection_permitting``.

THE BREAKAGE THIS PREVENTS (0.7.14, 20 Dec 2026): the storm physics, which won 27 of 27 rain-placement comparisons, was
taken only by a region, zoom globe or moving region started from GFS.  The same region from HRRR, RRFS, ECMWF or a kept
parent, the country command, and a plain ``forecast`` ran the older set and did not say so.

An option the run names (``--physics KEY=VALUE``, ``--convection SCHEME``) changes that option and nothing else.  THE
BREAKAGE THIS PREVENTS (0.7.14): ``forecast --convection off`` ran WSM6, YSU and Noah-MP, the WOOF-ArWen route's own set, in
place of Thompson, MYNN and Noah; and ``regional --forecast-arg=--physics=config_gwdo_scheme=off`` from GFS lost the
aerosol microphysics.  A named suite, profile or namelist replaces the set.  A scheme that only ArWen physics has
(``config_microp_scheme=mp_p3``) runs on ArWen physics with the default set's boundary layer, land and radiation cloud
(:func:`carried_flags`), and the run's first lines say so with the whole set.
Exact mode and the CPU referee take the native suite, never the profile.

ArWen physics stays selectable: ``--physics-suite arwen_mpas_column`` takes the road a bare run took before 0.4.6
(``forecast_door.resolve_door_physics``).

Two entry points:

* :func:`apply` for a parsed forecast-door namespace (``woof hex forecast``, every member and segment process);
* :func:`ensure` for the forecast-flag lists the other doors pass through (``--forecast-arg``, a moving case's
  ``physics_args``), so their plans, step rules, card prices and rosters see the suite the forecast will run.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
import json
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "gpuwm-hex.physics-default/v1"
TABLE_PATH = "data/profiles/physics-default.v1.json"

#: ``--convection`` names physics unless it is the door default.
_CONVECTION_DEFAULTS = ("auto", "")


@lru_cache(maxsize=1)
def load_table() -> Mapping[str, Any]:
    text = resources.files("woof.hex").joinpath(TABLE_PATH).read_text(encoding="utf-8")
    table = json.loads(text)
    if table.get("schema") != SCHEMA:
        raise ValueError(f"{TABLE_PATH}: schema {table.get('schema')!r} is not {SCHEMA}")
    rules = table.get("rules") or []
    if not rules or rules[-1].get("finest_dx_below_m") is not None:
        raise ValueError(f"{TABLE_PATH}: the last rule must match every mesh (finest_dx_below_m null)")
    return table


def arwen_suite() -> str:
    """The suite name that selects the WOOF-ArWen route as a bare run took it before 0.4.6."""
    return str(load_table()["arwen_suite"])


def default_suite(finest_dx_m: float | None = None) -> str:
    """The MPAS suite a run with no physics named takes on a mesh whose finest spacing is ``finest_dx_m``.

    ``None`` (spacing unknown at the caller) takes the suite every rule agrees on, else the last rule's."""
    return str(default_rule(finest_dx_m)["suite"])


def default_rule(finest_dx_m: float | None = None) -> Mapping[str, Any]:
    """The table's rule for a mesh whose finest spacing is ``finest_dx_m`` (None, unknown: the last rule's native suite)."""
    rules = load_table()["rules"]
    if finest_dx_m is None:
        return rules[-1]
    for rule in rules:
        bound = rule.get("finest_dx_below_m")
        if bound is None or float(finest_dx_m) < float(bound):
            return rule
    return rules[-1]


def default_label(finest_dx_m: float | None = None) -> str:
    """The default set's name as a line says it: ``convection_permitting + hrrr-like-aerosol``."""
    rule = default_rule(finest_dx_m)
    return str(rule["suite"]) + (f" + {rule['profile']}" if rule.get("profile") else "")


def record(finest_dx_m: float | None = None) -> dict[str, Any]:
    """What a receipt or plan says about a defaulted run."""
    rule = default_rule(finest_dx_m)
    return {**{k: rule[k] for k in ("id", "mode", "profile") if k in rule}, "route": load_table()["route"],
            "suite": rule["suite"], "finest_dx_m": finest_dx_m,
            "source": "the hex default (MPAS physics, one rule by finest spacing: data/profiles/physics-default.v1.json)",
            "why": rule["why"]}


def _flag_name(item: str) -> str:
    return str(item).split("=", 1)[0]


def _unwrap(items: Iterable[Any]) -> list[str]:
    """``--forecast-arg=X`` spellings reduced to ``X`` (a door's own argv may carry them)."""
    out = []
    for item in items or ():
        text = str(item)
        out.append(text.split("=", 1)[1] if text.startswith("--forecast-arg=") else text)
    return out


def _extension_keys() -> frozenset[str]:
    """The ``--physics`` keys the MPAS route reads beside MPAS's own ``config_*`` options."""
    from .mpasphys import gwdo_version, mmm_version
    from .mpasphys.rrfs import closures, mynn_math, tempo_math, trials
    return frozenset({"tc_flux_curve", "tc_spray", *gwdo_version.KEYS, *mmm_version.KEYS, *closures.KEYS,
                      *mynn_math.KEYS, *tempo_math.KEYS, *trials.KEYS})


def _on_the_default(key: str, value: str) -> bool:
    """Whether one option can be laid over the default set, i.e. the MPAS route runs it.

    False for a scheme only ArWen physics has and for WOOF-ArWen's own option names (``mp_physics=8``)."""
    key, value = key.strip().casefold(), value.strip().strip("'\"").strip()
    if not key.startswith("config_"):
        return key in _extension_keys()
    from .mpasphys.resident_v842 import RESIDENT_SCHEMES
    from .physics_suites import load_table as suites_table
    table = suites_table()
    slot = next((name for name, row in table["mpasphys_v842"]["slots"].items() if row.get("selector") == key), None)
    if slot is None or value in ("suite", "off") or value in RESIDENT_SCHEMES.get(slot, ()):
        return True
    return value not in (table["options"].get(key) or {})  # known to neither: the MPAS route refuses it by name


def _convection_on_the_default(value: Any) -> bool:
    from .mpasphys.forecast_v842 import convection_scheme
    from .mpasphys.resident_v842 import RESIDENT_SCHEMES
    text = str(value or "").strip().lower()
    return text in (*_CONVECTION_DEFAULTS, "off") or convection_scheme(text) in RESIDENT_SCHEMES["convection"]


def _partners(items: Sequence[str]) -> list[str]:
    """What one named option cannot run without: YSU's boundary layer reads the Monin-Obukhov surface layer's fields and
    MPAS refuses it with MYNN's, the default set's."""
    picks = {key.strip().casefold(): value.strip().strip("'\"") for key, _, value in
             (item.partition("=") for item in physics_overrides(items))}
    if picks.get("config_pbl_scheme") == "bl_ysu" and "config_sfclayer_scheme" not in picks:
        return ["config_sfclayer_scheme=sf_monin_obukhov_rev"]
    return []


def _values(items: Sequence[str], flag: str) -> list[str]:
    """Every value ``flag`` is given in an unwrapped flag list (``--flag=V`` or ``--flag V``)."""
    found = []
    for index, item in enumerate(items):
        name, equals, value = str(item).partition("=")
        if name == flag:
            found.append(value if equals else (str(items[index + 1]) if index + 1 < len(items) else ""))
    return found


def names_physics(flags: Sequence[Any] | None) -> bool:
    """Whether a forecast-flag list replaces the run's physics set, so no default applies: a suite, a profile, a
    namelist, a backend other than the MPAS route, or an option only ArWen physics runs."""
    items = _unwrap(flags or ())
    if any(_flag_name(item) in ("--physics-profile", "--physics-suite", "--physics-namelist") for item in items):
        return True
    return (any(value != "mpasphys" for value in _values(items, "--physics-backend"))
            or any(not _on_the_default(*value.partition("=")[::2]) for value in _values(items, "--physics"))
            or any(not _convection_on_the_default(value) for value in _values(items, "--convection")))


def _native_only(items: Sequence[str]) -> bool:
    """Whether the run asks for the reference: exact mode, or a slot on the CPU referee, which has no profile."""
    from .global_door import forecast_arg_physics
    if forecast_arg_physics(items).get("mode") not in (None, "correct"):
        return True
    return (any(value != "hex-cuda" for value in _values(items, "--physics-default-backend"))
            or any(key.strip().endswith("_backend") and value.strip().strip("'\"") != "hex-cuda"
                   for key, _, value in (item.partition("=") for item in _values(items, "--physics"))))


def _names_les_dynamics(flags: Sequence[Any] | None) -> bool:
    """Whether the request selected MPAS's prognostic large-eddy dynamics."""
    items = _unwrap(flags or ())
    index = 0
    while index < len(items):
        item = str(items[index])
        name, equals, value = item.partition("=")
        if name == "--dynamics":
            if not equals and index + 1 < len(items):
                index += 1
                value = str(items[index])
            if str(value).split("=", 1)[0].strip().casefold() == "config_les_model":
                return True
        index += 1
    return False


def _add_les_column_defaults(items: list[str]) -> list[str]:
    """Make the LES request explicit without replacing any caller-selected scheme."""
    if not _names_les_dynamics(items):
        return items
    selected = set(physics_overrides(items))
    defaults = (
        "config_pbl_scheme=off",
        "config_convection_scheme=off",
        "config_gwdo_scheme=off",
    )
    return [*items, *(f"--physics={item}" for item in defaults if item not in selected)]


def names_suite(flags: Sequence[Any] | None) -> bool:
    """Whether a forecast-flag list names its whole set: a suite, a profile, a namelist or another backend."""
    items = _unwrap(flags or ())
    return (any(_flag_name(item) in ("--physics-profile", "--physics-suite", "--physics-namelist") for item in items)
            or any(value != "mpasphys" for value in _values(items, "--physics-backend")))


def _profile_schemes(items: Sequence[str], profile: str | None) -> list[str]:
    """``KEY=SCHEME`` items with the scheme ``profile`` sets for the same slot in its place (under 10 km the default
    set's microphysics is aerosol-aware Thompson, not the suite's plain Thompson)."""
    if not profile:
        return list(items)
    from .physics_suites import load_table as suites_table
    options = (suites_table()["experimental_profiles"].get(profile) or {}).get("options") or {}
    out = []
    for item in items:
        key = item.partition("=")[0]
        out.append(f"{key}={options[key]}" if isinstance(options.get(key), str) else item)
    return out


def carried_flags(flags: Sequence[Any] | None, finest_dx_m: float | None = None, *,
                  missing_species: Sequence[str] = ()) -> list[str]:
    """The suite and schemes that run an option only ArWen physics has beside the default set's other schemes; empty when
    the run names its set or no suite runs the option that way.  ``missing_species``: the profile's start fields the
    run's start lacks; then the suite's own schemes are carried, not the profile's.

    THE BREAKAGE THIS PREVENTS (0.7.14): ``forecast --physics config_microp_scheme=mp_p3`` changed MYNN and Noah to YSU
    and Noah-MP, WOOF-ArWen's own set, and a plain region that named TEMPO, NSSL or P3 was refused.  And (0.7.13):
    ``--physics config_radt_lw_scheme=rrtmgp_lw``, the radiation that costs a seventh of RRTMG's, ran WSM6, YSU and
    Noah-MP in place of aerosol-aware Thompson, MYNN and Noah."""
    items = _unwrap(flags or ())
    if names_suite(items):
        return []
    from .mpasphys.forecast_v842 import convection_scheme
    from .scheme_routes import carrier
    word = next((value for value in reversed(_values(items, "--convection")) if not _convection_on_the_default(value)), None)
    picks = [*physics_overrides(items), *([f"config_convection_scheme={convection_scheme(word)}"] if word else [])]
    if not picks or not all(pick.strip().casefold().startswith("config_") for pick in picks):
        return []
    rule = default_rule(finest_dx_m)
    found = carrier(rule["suite"], picks)
    if found is None:
        return []
    carried = _profile_schemes(found["physics"], None if missing_species else rule.get("profile"))
    return [f"--physics-suite={found['suite']}", *(f"--physics={item}" for item in carried)]


def ensure(flags: Sequence[Any] | None, finest_dx_m: float | None = None) -> list[str]:
    """The flags with the default set added in front of any option they name; unchanged when they name a set."""
    items = [str(item) for item in flags or ()]
    if names_physics(items):
        return _add_les_column_defaults([*carried_flags(items, finest_dx_m), *items])
    from .global_door import forecast_arg_physics
    plain = _unwrap(items)
    rule, native = default_rule(finest_dx_m), _native_only(plain)
    return _add_les_column_defaults([
        *items, f"--physics-suite={rule['suite']}",
        *([f"--physics-mode={rule['mode']}"] if "mode" in rule and not forecast_arg_physics(plain).get("mode") else []),
        *([f"--physics-profile={rule['profile']}"] if "profile" in rule and not native else []),
        *(f"--physics={item}" for item in _partners(plain)),
    ])


#: The slots of a set, in the order and words the printed line gives them.
_SLOT_WORDS = (("microphysics", "microphysics"), ("convection", "convection"), ("pbl", "boundary layer"),
               ("surface_layer", "surface layer"), ("land_surface", "land"), ("gwdo", "mountain drag"),
               ("radiation_lw", "longwave"), ("radiation_sw", "shortwave"), ("cloudiness", "cloud fraction"))


def describe(flags: Sequence[Any] | None, finest_dx_m: float | None = None) -> str | None:
    """The whole physics set these forecast flags run on a mesh of this finest spacing, in one line; None when they do
    not resolve (the forecast door then refuses them in its own words)."""
    import argparse

    from .global_door import forecast_arg_physics
    given = _unwrap(flags or ())
    items = _unwrap(ensure(flags, finest_dx_m))
    named = forecast_arg_physics(items)
    convection = next((word for word in reversed(_values(items, "--convection"))
                       if word.strip().lower() not in _CONVECTION_DEFAULTS), None)
    picks = physics_overrides(items)
    own = [*physics_overrides(given), *([f"--convection {convection}"] if convection else [])]
    request = argparse.Namespace(
        physics_namelist=None, physics_suite=named.get("suite"), physics_profile=named.get("profile"),
        physics=picks or None, physics_mode=named.get("mode"), convection=convection or "auto",
        physics_backend=named.get("backend"), physics_correct_skip=None, physics_default_backend=None)
    if named.get("namelist"):
        return f"physics: the namelist {named['namelist']}"
    try:
        from .mpasphys.forecast_v842 import native_route
        config, _text = native_route(request, default_mode="correct")
        if config is not None:
            chosen, options = dict(config.selectors), dict(config.options)
        else:
            from .physics_suites import engine_selector_aliases, parse_override, resolve_physics
            wanted = [*picks, *([f"config_convection_scheme={convection}"] if convection else [])]
            resolved = resolve_physics(named.get("suite"), dict(parse_override(item) for item in wanted),
                                       nominal_dx_m=finest_dx_m)
            slots = {"config_microp_scheme": "microphysics", "config_convection_scheme": "convection",
                     "config_pbl_scheme": "pbl", "config_sfclayer_scheme": "surface_layer",
                     "config_lsm_scheme": "land_surface", "config_gwdo_scheme": "gwdo",
                     "config_radt_lw_scheme": "radiation_lw", "config_radt_sw_scheme": "radiation_sw",
                     "config_radt_cld_scheme": "cloudiness"}
            chosen = {slots[key]: value for key, value in resolved.selectors.items() if key in slots}
            options, named = {}, {**named, "suite": resolved.suite}
    except Exception:
        return None
    words = {slot: str(chosen.get(slot, "off")) for slot, _name in _SLOT_WORDS}
    limit = options.get("config_hex_convection_off_below_m")
    if limit:
        words["convection"] += f" in cells of {float(limit) / 1000.0:g} km and coarser, off in finer ones"
    if options.get("config_hex_icloud_bl"):
        words["pbl"] += " with its cloud in the radiation"
    label = str(named.get("suite")) + (f" + {named['profile']}" if named.get("profile") else "")
    if not names_physics(given):
        bound = default_rule(finest_dx_m).get("finest_dx_below_m")
        why = f", the default under {float(bound) / 1000.0:g} km" if bound else ", the default at this spacing"
        if not bound and named.get("suite") == "convection_permitting" and not named.get("profile"):
            # THE BREAKAGE THIS PREVENTS (row 643 of the 20 Dec 2026 list): a run of 10 km and coarser ran another
            # suite than MPAS-A's own default there and said nothing of it.
            why += (" (MPAS-A's own default at 10 km and coarser is mesoscale_reference: --physics-suite "
                    "mesoscale_reference runs it, at about 3.3 times the cost)")
    elif not any(flag in ("--physics-suite", "--physics-profile", "--physics-backend") for flag in map(_flag_name, given)):
        why = ", ArWen physics, the only one that runs " + ", ".join(own)
    else:
        why = ""
    return (f"physics: {label}{why}: " + ", ".join(f"{name} {words[slot]}" for slot, name in _SLOT_WORDS)
            + (f". Set by this run: {', '.join(own)}" if own else ""))


def say(door: str, flags: Sequence[Any] | None, finest_dx_m: float | None = None) -> str | None:
    """Print the set a command's forecast will run, before anything is built (stderr)."""
    import sys
    line = describe(flags, finest_dx_m)
    if line:
        print(f"woof hex {door}: {line}", file=sys.stderr, flush=True)
    return line


def say_namespace(arguments: Any, defaulted: Mapping[str, Any] | None) -> None:
    """The forecast door's lines: the whole set it runs, and what a default left out for want of a field in the start."""
    import sys
    flags = _namespace_flags(arguments)
    line = describe(flags, (defaulted or {}).get("finest_dx_m"))
    if line:
        print(f"woof hex forecast: {line}" + ("" if defaulted is None else f" (the default; --physics-suite "
              f"{arwen_suite()} runs ArWen physics)"), file=sys.stderr, flush=True)
    if (defaulted or {}).get("profile_left_out"):
        print(f"woof hex forecast: {defaulted['profile_left_out']}", file=sys.stderr, flush=True)


def physics_overrides(flags: Sequence[Any] | None) -> list[str]:
    """Every ``--physics KEY=VALUE`` a forecast-flag list carries, in order, as ``KEY=VALUE`` (either spelling:
    ``--physics=KEY=VALUE`` or two items; ``--physics-mode`` and the other ``--physics-*`` flags are not overrides)."""
    items = _unwrap(flags or ())
    found: list[str] = []
    index = 0
    while index < len(items):
        flag, equals, value = items[index].partition("=")
        if flag == "--physics":
            if not equals:
                if index + 1 >= len(items):
                    break  # the forecast door refuses a flag with no value by name
                index += 1
                value = items[index]
            found.append(value)
        index += 1
    return found


def init_flags(flags: Sequence[Any] | None) -> list[str]:
    """Forward the resolved recipe to cold initialization, preserving native case-7 init.

    An ArWen-route suite is forwarded WITH the run's single scheme choices (``--physics KEY=VALUE``), and choices
    named with no suite are forwarded under the suite the forecast door gives them (the WOOF-ArWen suite).  THE BREAKAGE
    THIS PREVENTS (2026-11-09, a zoom globe from ERA5 1957-12-18T12 on the WOOF-ArWen suite with NSSL two-moment
    microphysics picked): only the suite was forwarded, so the init was built for the suite's own microphysics, had
    no variable for the picked scheme's species (NSSL's ten, P3's qib and qir, TEMPO's nwfa and nifa) and the
    forecast refused at its physics start.  A request that names a suite and no choice forwards exactly what it did.
    """
    from .global_door import forecast_arg_physics
    from .physics_suites import DEFAULT_SUITE, mpas_suite_names, suite_names
    named = forecast_arg_physics(_unwrap(flags or ()))
    if named.get("profile"):
        return ["--physics-profile", named["profile"]]
    suite = named.get("suite")
    if suite is None and named.get("backend") == "mpasphys":
        return []  # The forecast uses the native MPAS suite and its case-7 start.
    picks = [item for override in physics_overrides(flags) for item in ("--physics", override)]
    if suite is None and picks and not named.get("namelist"):
        suite = DEFAULT_SUITE
    if suite and suite in suite_names() and suite not in mpas_suite_names():
        return ["--physics-suite", suite, *picks]
    if suite and init_producer(suite):
        # A suite whose model initializes with its own producer (RRFS-MPAS: hrrrv5 and the rrfs_* suites, RUC on
        # nine soil levels).  THE BREAKAGE IT PREVENTS: `woof hex regional --forecast-arg=--physics-suite=hrrrv5`
        # built MPAS-A's Noah four-layer case-7 init for a RUC suite, because hrrrv5 is listed with MPAS's own suites.
        return ["--physics-suite", suite, *producer_land(flags, suite)]
    return []


def start_physics(flags: Sequence[Any] | None) -> dict[str, Any]:
    """``suite``, ``profile`` and ``picks`` of :func:`init_flags`' words, as init_sources.ruc_soil_row reads them."""
    words = init_flags(flags)
    after = lambda flag: [words[i + 1] for i, word in enumerate(words) if word == flag]
    return {"suite": next(iter(after("--physics-suite")), None), "profile": next(iter(after("--physics-profile")), None),
            "picks": after("--physics") or None}


def producer_land(flags: Sequence[Any] | None, suite: str) -> list[str]:
    """``--physics config_lsm_scheme=NAME`` for the init of a producer suite whose run takes another land surface that
    producer has a soil column for (Noah's four layers on hrrrv5), else nothing.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.15): the start was built for RUC's nine levels whatever land surface the
    run took, and the forecast refused it when everything was ready."""
    from .mpasphys.rrfs.cold_start_rrfs import producer_for_suite
    picks = dict(item.split("=", 1) for item in physics_overrides(flags) if "=" in item)
    scheme = picks.get("config_lsm_scheme")
    if scheme is None:
        return []
    own, chosen = producer_for_suite(suite), producer_for_suite(suite, land_scheme=scheme)
    if own is None or own[1]["soil"] == chosen[1]["soil"]:
        return []
    return ["--physics", f"config_lsm_scheme={scheme}"]


def init_producer(suite: str) -> bool:
    """Whether ``suite`` initializes through its own producer row (data/profiles/init-producers.v1.json)."""
    from .mpasphys.rrfs.cold_start_rrfs import producer_for_suite
    try:
        return producer_for_suite(suite) is not None
    except Exception:
        return False


def _namespace_flags(arguments: Any) -> list[str]:
    """A parsed forecast-door namespace's physics flags, as the flag list the other doors pass."""
    from .physics_backend_admission import DEFAULT_BACKEND
    given = lambda name: getattr(arguments, name, None) not in (None, "")
    flags = [f"--{name.replace('_', '-')}={getattr(arguments, name)}"
             for name in ("physics_profile", "physics_suite", "physics_namelist", "physics_mode", "physics_default_backend")
             if given(name)]
    if getattr(arguments, "physics_backend", None) not in (None, DEFAULT_BACKEND):
        flags.append(f"--physics-backend={arguments.physics_backend}")
    if given("convection"):
        flags.append(f"--convection={arguments.convection}")
    return [*flags, *(f"--physics={item}" for item in (getattr(arguments, "physics", None) or ()))]


def namespace_names_physics(arguments: Any) -> bool:
    """Whether a parsed forecast-door namespace names the run's physics set."""
    return names_physics(_namespace_flags(arguments))


def _missing_species(arguments: Any, profile: str) -> list[str]:
    """The fields ``profile`` reads that the run's start file does not carry (none when the run names no start yet)."""
    from pathlib import Path

    from .physics_suites import load_table as suites_table
    init = getattr(arguments, "init", None)
    if init is None or not Path(init).is_file():
        return []
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF
    with NETCDF, Dataset(str(init)) as start:
        return sorted(set(suites_table()["experimental_profiles"][profile]["required_init_fields"]) - set(start.variables))


def apply(arguments: Any, finest_dx_m: float | None = None) -> dict[str, Any] | None:
    """Give a forecast-door namespace that names no physics set the default one for its mesh; returns the record, or
    None when the run named its own set (then nothing changes).

    A start file made without the aerosol fields (``init`` with no profile, or a release before 0.7.15) cannot start the
    storm physics' microphysics.  Such a run keeps the suite's own Thompson, and the record says which fields the start
    lacks and how to make one that has them."""
    named = namespace_names_physics(arguments)
    if named and names_suite(_namespace_flags(arguments)):
        return None
    if finest_dx_m is None:
        from .forecast_door import mesh_nominal_dx_m
        try:
            finest_dx_m = mesh_nominal_dx_m(arguments)
        except (OSError, ValueError, KeyError, AttributeError):
            finest_dx_m = None  # the door refuses the mesh by name further down
    if named:
        from .global_door import forecast_arg_physics
        profile = default_rule(finest_dx_m).get("profile")
        carried = carried_flags(_namespace_flags(arguments), finest_dx_m,
                                missing_species=_missing_species(arguments, profile) if profile else ())
        if carried:
            arguments.physics_suite = forecast_arg_physics(carried)["suite"]
            arguments.physics = [*physics_overrides(carried), *(arguments.physics or ())]
        return None
    block = record(finest_dx_m)
    if block.get("profile") and _native_only(_namespace_flags(arguments)):
        block.pop("profile")
    elif block.get("profile"):
        missing = _missing_species(arguments, block["profile"])
        if missing:
            block["profile_left_out"] = (
                f"{getattr(arguments, 'init', None)} has no {', '.join(missing)}, so this run keeps the suite's own "
                f"Thompson microphysics in place of {block.pop('profile')}. Make the start with `woof hex init-source "
                f"... --physics-profile {default_rule(finest_dx_m)['profile']}` to run the storm physics")
    arguments.physics_suite = block["suite"]
    partners = _partners(_namespace_flags(arguments))
    if partners:
        arguments.physics = [*(arguments.physics or ()), *partners]
    if block.get("profile"):
        arguments.physics_profile = block["profile"]
    arguments.physics_default = block
    return block


def suite_takes_door_step(named: Mapping[str, Any]) -> bool:
    """Whether a door's named physics (``global_door.forecast_arg_physics``) takes the forecast door's own step for
    that suite, so the door passes no mesh ``--dt`` of its own.  The WOOF-ArWen suite named alone keeps the door's mesh
    step, exactly as a bare run did before 0.4.6."""
    if named.get("namelist"):
        return True
    suite = named.get("suite")
    return bool(suite) and suite != arwen_suite()


def suite_deck_step(named: Mapping[str, Any], finest_dx_m: Any) -> dict[str, Any] | None:
    """The step the forecast door takes from a named suite's own per-mesh deck, or None when it has no row here.

    hrrrv5 carries NOAA's rrfs-workflow ``config.meshdep`` rows (``workflow_meshdep`` in the suites table): on a mesh
    whose nominal spacing is within ``within_factor`` of a row's, a forecast with no ``--dt`` runs that row's step
    (20 s near 3 km), not the 6 s per km rule (``mpasphys.forecast_v842._workflow_meshdep``).  This reads the same
    rows by the same nearest-within-factor choice, so a door can say and price the step that will run.  A namelist
    decides its own step and has no deck here.
    """
    suite = named.get("suite")
    if not suite or named.get("namelist") or finest_dx_m is None:
        return None
    try:
        dx = float(finest_dx_m)
    except (TypeError, ValueError):
        return None
    if not dx > 0.0:
        return None
    import math

    from .physics_suites import load_table as suites_table

    for key, route in suites_table().items():
        spec = route.get("workflow_meshdep") if isinstance(route, Mapping) else None
        if not spec or str((spec.get("when") or {}).get("config_physics_suite")) != str(suite):
            continue
        pick = min(spec["meshes"], key=lambda m: abs(math.log(dx / float(m["nominal_dx_m"]))))
        if abs(math.log(dx / float(pick["nominal_dx_m"]))) > math.log(
                float(pick.get("within_factor", spec.get("within_factor", 1.2)))):
            return None
        return {"dt_seconds": float(pick["dt"]), "substeps": int(pick["substeps"]), "mesh": str(pick["mesh"]),
                "source": f"{suite} deck row {pick['mesh']} ({key})"}
    return None


#: The storm suite whose zoom globes take the longer step below.
LONGER_STEP_SUITE = "convection_permitting"
#: NOAA's own step near 3 km (20 s; hrrrv5's deck runs it) as seconds per km of the fine spacing, and the room it must
#: leave under the mesh's own measured limit.
LONGER_STEP_SECONDS_PER_KM = 20.0 / 3.0
LONGER_STEP_MARGIN = 1.10


def longer_step(named: Mapping[str, Any], finest_dx_m: Any, courant_limit_seconds: Any) -> float | None:
    """The step longer than 6 s per km that a storm-scale mesh of ``convection_permitting`` runs, or None.

    20 s near 3 km.  The 96 -> 3 km zoom globe of 115,010 cells (GFS 19 May 2025 18Z, RTX 5090, 21 Dec 2026) ran 24 h
    at 20 s with no non-finite value, and beside it at 18 s for 18 h: the same storm lines, and after
    18 h 12.38 against 12.53 mm of rain over the 3 km part and 1.8727 against 1.8733 mm of convective rain globally.
    24 s and longer stay out: every 3 km zoom globe the generator makes today has a measured limit under 24 s (22.4 s on
    the 96 -> 3 km one), and in October 2026 30 s blew up at its third step.  With less than ``LONGER_STEP_MARGIN``
    of room under its limit a mesh keeps MPAS's 6 s per km.  ``None`` for the limit is a plan before the mesh is
    built: it reads the step such a mesh normally runs."""
    if named.get("suite") != LONGER_STEP_SUITE or named.get("namelist"):
        return None
    from .mpas_defaults import default_dt_seconds

    try:
        dx = float(finest_dx_m)
        rule = float(default_dt_seconds(dx)["dt_seconds"])
    except (TypeError, ValueError):
        return None
    if dx >= 10_000.0:
        return None
    for seconds in range(int(LONGER_STEP_SECONDS_PER_KM * dx / 1000.0 + 1.0e-9), 0, -1):
        if 60 % seconds == 0:            # every whole-minute output time and the hour stand on a step
            fits = courant_limit_seconds is None or float(courant_limit_seconds) >= LONGER_STEP_MARGIN * seconds
            return float(seconds) if seconds > rule and fits else None
    return None


def forecast_step(named: Mapping[str, Any], dt_seconds: Any, finest_dx_m: Any,
                  courant_limit_seconds: Any = None) -> dict[str, Any]:
    """The step a door's forecast will run on its mesh, and why: what :func:`door_step` passes, read back.

    ``dt_seconds`` is the mesh's admitted step, ``courant_limit_seconds`` the largest step the mesh's own shortest
    edge admits (``mesh_point.choose_timestep``).  The result names the step, its source and its margin under the
    limit, so the plan, the ADMIT line, the receipt and the card price all state the step the run takes.
    """
    passed = door_step(named, dt_seconds, finest_dx_m, courant_limit_seconds)
    deck = suite_deck_step(named, finest_dx_m) if suite_takes_door_step(named) else None
    if passed:
        step, source = float(passed[1]), "the mesh's admitted step"
        if step == longer_step(named, finest_dx_m, courant_limit_seconds):
            source = "NOAA's 20 s at 3 km, scaled to the fine spacing"
        if deck is not None and courant_limit_seconds is not None and deck["dt_seconds"] > float(courant_limit_seconds):
            source = (f"the mesh's admitted step: {deck['source']} asks {deck['dt_seconds']:g} s, over this mesh's "
                      f"limit of {float(courant_limit_seconds):.3f} s")
    elif deck is not None:
        step, source = deck["dt_seconds"], deck["source"]
    elif named.get("namelist"):
        return {"dt_seconds": None, "source": "the namelist's config_dt"}
    elif dt_seconds is not None and finest_dx_m is not None:
        from .mpas_defaults import default_dt_seconds

        step, source = float(default_dt_seconds(float(finest_dx_m))["dt_seconds"]), "6 s per km of the fine spacing"
        planned = longer_step(named, finest_dx_m, None) if courant_limit_seconds is None else None
        if planned is not None:
            step, source = planned, "NOAA's 20 s at 3 km, scaled to the fine spacing, where the built mesh's limit admits it"
    else:
        return {"dt_seconds": None if dt_seconds is None else float(dt_seconds), "source": "the mesh row's step"}
    out: dict[str, Any] = {"dt_seconds": step, "source": source}
    if courant_limit_seconds is not None:
        out["courant_limit_seconds"] = float(courant_limit_seconds)
        out["margin"] = float(courant_limit_seconds) / step
    return out


def region_step(named: Mapping[str, Any], row_dt_seconds: Any, finest_dx_m: Any,
                courant_limit_seconds: Any) -> dict[str, Any]:
    """The step ``woof hex regional`` runs on its cut: the step the global door runs on the same spacing
    (:func:`forecast_step`: hrrrv5's deck step, ``convection_permitting``'s 20 s near 3 km) where it is longer than the
    row's and the mesh's own limit holds it, else the row's step (``--dt row``, Courant-stepped on the real shortest
    edge).  ``dt_arg`` is the ``--dt`` the door passes.

    THE BREAKAGE THIS PREVENTS (row 729 of the 20 Dec 2026 list): a 3 km region stepped every 18 s where the forecast
    command, the zoom globe and NOAA's setup use 20 s, 11 % more steps an hour, on a cut whose shortest edge (2,443 m,
    a limit of 22.7 s) holds 20 s.  A namelist keeps its own ``config_dt`` (the row road), and so does a mesh whose
    limit is unknown."""
    row = float(row_dt_seconds)
    kept = {"dt_seconds": row, "dt_arg": "row", "source": "the mesh row's step"}
    if courant_limit_seconds is not None:
        kept.update(courant_limit_seconds=float(courant_limit_seconds), margin=float(courant_limit_seconds) / row)
    if named.get("namelist") or courant_limit_seconds is None or finest_dx_m is None:
        return kept
    from .errors import MpasPortError

    try:
        run = forecast_step(named, row, finest_dx_m, courant_limit_seconds)
    except MpasPortError:
        return kept
    step = run.get("dt_seconds")
    if step is None or float(step) <= row or float(step) > float(courant_limit_seconds):
        return kept
    return {**run, "dt_arg": f"{float(step):g}"}


def door_step(named: Mapping[str, Any], dt_seconds: Any, finest_dx_m: Any,
              courant_limit_seconds: Any = None) -> list[str]:
    """The ``--dt`` a door passes the forecast door beside its physics.

    A named MPAS suite takes the forecast door's own step for it (``mpas_defaults.default_dt_seconds``: 6 s per km
    of the finest nominal spacing), so the door passes no step of its own -- unless the door's mesh step is SHORTER
    than that rule, and then the mesh step is passed.  THE BREAKAGE THIS PREVENTS (shapes run zc1200, 2026-10-29,
    eight-card system): the 96 -> 3 km zoom globe with a 1,200 km core was admitted at 12 s (shortest dual edge 1,342 m,
    acoustic Courant limit 12.45 s), but the default MPAS suite stepped it at the rule's 18 s, 1.45x past the
    mesh's own measured limit, because the zoom door passed no ``--dt`` beside the suite.  A namelist (its
    ``config_dt`` decides) and the WOOF-ArWen suite keep their roads unchanged."""
    if not suite_takes_door_step(named):
        return ["--dt", str(dt_seconds)]
    if named.get("namelist") or dt_seconds is None or finest_dx_m is None:
        return []
    from .mpas_defaults import default_dt_seconds

    rule = float(default_dt_seconds(float(finest_dx_m))["dt_seconds"])
    if float(dt_seconds) < rule:
        return ["--dt", str(dt_seconds)]
    # THE BREAKAGE THIS PREVENTS (18 Nov 2026, zoom-globe twins on a 16 GB card): the comparison above is
    # against the 6 s per km rule, but hrrrv5 runs its own deck step (NOAA's 20 s near 3 km).  A 3 km mesh admitted
    # at 18 s whose shortest edge puts its limit under 20 s (a 24 km-background globe: 19.6 s; a 12 km-rim region:
    # 19.9 s) got no --dt, so the forecast stepped it past the mesh's own limit.  With the limit given, such a mesh
    # runs its admitted step; a mesh the deck step fits keeps NOAA's deck untouched.
    if courant_limit_seconds is not None:
        deck = suite_deck_step(named, finest_dx_m)
        if deck is not None and deck["dt_seconds"] > float(courant_limit_seconds):
            return ["--dt", str(dt_seconds)]
        longer = longer_step(named, finest_dx_m, courant_limit_seconds)
        if longer is not None:
            return ["--dt", str(longer)]
    return []


def is_arwen_default(suite: str | None, *, overrides: Any = None, namelist: Any = None,
                     convection: Any = "auto") -> bool:
    """True when a request names the WOOF-ArWen suite and nothing else: the road a bare run took before 0.4.6."""
    return (suite == arwen_suite() and not overrides and namelist is None
            and str(convection or "auto").strip().lower() in _CONVECTION_DEFAULTS)

"""Named member physics selections and fixed surface-state controls.

This roster changes existing single-run selectors and initial surface state.
Preparation remains the ordinary source chain. A prepared authority is
shared only when its trajectory and complete preparation configuration
match; different soil layouts never borrow each other's prepared cache.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, fields
import functools
import hashlib
import json
from numbers import Real
import re
import struct

from woof.ensemble.surface_controls import DEFAULTS, OPTIONS, validate_surface_recipe

LAND_KEYS = frozenset({"sf_surface_physics", "num_soil_layers"})
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


@functools.cache
def member_physics_keys():
    """Use the ordinary schema, keeping source layout and draws out of arms.

    Computed once: the answer is fixed by the RunConfig class, and the roster
    check asks it for every member."""
    from woof.config import RunConfig
    from woof.experiment import _SHARED_FORBIDDEN
    source = SOURCE_RUN_FIELDS | frozenset(_SHARED_FORBIDDEN) | frozenset({
        "eta_levels", "map_proj", "terrain_opt", "hill_height", "hill_halfwidth",
        "open_x", "open_y", "time_step_sound", "min_time_step_sound",
        "use_adaptive_time_step", "step_to_output_time", "adaptation_domain",
        "target_cfl", "target_hcfl", "max_step_increase_pct", "starting_time_step",
        "starting_time_step_den", "max_time_step", "max_time_step_den",
        "min_time_step", "min_time_step_den", "adaptive_nest_lattice",
    })
    # Stochastic settings retain their own configuration and RNG owners.
    return frozenset(item.name for item in fields(RunConfig)
        if item.name not in source and not item.name.startswith(("spp_", "inflow_perturbation")))


def normalize_member_variants(value, count, *, ladder=False):
    """Validate a complete named roster without importing numerical code."""
    if not isinstance(value, (tuple, list)) or len(value) != count:
        raise ValueError("member_variants must contain one named record for every requested member")
    result = []
    names = set()
    descriptors = {}
    for number, row in enumerate(value):
        if not isinstance(row, dict) or set(row) - {"name", "physics", "surface", "wind", "anomaly", "seed"}:
            raise ValueError(f"member variant {number} takes name, physics, surface, wind, anomaly and seed")
        seed = row.get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2 ** 63):
            raise ValueError(f"member variant {number} seed must be a whole number from 0 to 2**63 - 1")
        anomaly = row.get("anomaly")
        if anomaly is not None and not (isinstance(anomaly, str) and re.fullmatch(r"[0-9a-f]{64}", anomaly)):
            raise ValueError(f"member variant {number} anomaly must be its declaration's sha256 "
                             "(woof.ensemble.roster_anomaly)")
        name = row.get("name")
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"member variant {number} needs a single identifier of at most 64 characters")
        if name in names:
            raise ValueError(f"member variant names must be unique: {name}")
        names.add(name)
        physics = row.get("physics", {})
        if not isinstance(physics, dict):
            raise ValueError(f"member variant {name} physics must be a table")
        unknown = set(physics) - member_physics_keys()
        if unknown:
            raise ValueError(f"member variant {name} physics has unsupported keys {sorted(unknown)}; "
                             "use existing single-run physics selectors. Geometry and clocks stay "
                             "source-bound, and stochastic controls keep their own admission; "
                             "otherwise the member would borrow the wrong prepared grid or bypass a refusal")
        if set(physics) & LAND_KEYS:
            if not LAND_KEYS <= set(physics) or any(type(physics[key]) is not int for key in LAND_KEYS):
                raise ValueError(f"member variant {name} must name both integer land selectors")
            from types import SimpleNamespace
            from woof.config import soil_layer_count
            try:
                soil_layer_count(SimpleNamespace(**{key: physics[key] for key in LAND_KEYS}))
            except ValueError as exc:
                raise ValueError(f"member variant {name}: {exc}; another pairing would initialize "
                                 "the wrong land column") from exc
            except ModuleNotFoundError as exc:
                # The preparation-only RW-WPS package stages no forecast-side
                # soil contract (woof.config defers scheme 3's read for that
                # reason; tools/build_rw_wps_release.py names why). The pairing
                # is checked again by the forecast door that runs the member,
                # which carries the contract; a preparation install cannot run
                # the column the check protects. Any other missing module is a
                # packaging defect and still raises.
                if not (exc.name or "").startswith("woof.core."):
                    raise
        surface = row.get("surface", {})
        if not isinstance(surface, dict) or set(surface) - set(OPTIONS):
            raise ValueError(f"member variant {name} surface takes soil_moisture_scale and sst_offset_k")
        if any(isinstance(item, bool) or not isinstance(item, Real) for item in surface.values()):
            raise ValueError(f"member variant {name} names fixed scalar surface controls; "
                             "interval draws belong to the surface-state recipe")
        surface = {**DEFAULTS, **surface}
        surface = validate_surface_recipe({"kind": "surface-state", **surface})
        surface.pop("kind")
        wind = row.get("wind", 0.0)
        if wind:
            from woof.ensemble.initial_perturbation import validate_initial_perturbation
            wind = validate_initial_perturbation({"kind": "uniform-wind", "amplitude": wind})["amplitude"]
        elif isinstance(wind, bool) or not isinstance(wind, Real) or wind != 0:
            raise ValueError("member wind amplitude must be finite nonnegative m/s")
        descriptor = (_canonical(physics), surface_binding_key(surface))
        if anomaly is not None:
            # The roster's anomaly declaration makes the member, on its shared trajectory.
            descriptor += (anomaly,)
        if seed is not None:
            descriptor += (seed,)       # the number its stochastic physics draws from (seeds.variant_seed)
        if descriptor in descriptors and not ladder:
            raise ValueError(f"member variants {descriptors[descriptor]} and {name} select identical "
                             "FP32 physics and surface controls; repeating them would fabricate ensemble size")
        descriptors[descriptor] = name
        result.append({"name": name, "physics": dict(physics), "surface": surface, **({"wind": wind} if wind else {}),
                       **({"anomaly": anomaly} if anomaly is not None else {}),
                       **({"seed": seed} if seed is not None else {})})
    return tuple(result)


def member_surface_options(request, member_id):
    """The selected member's fixed GPU descriptor, or the ordinary shared one."""
    variants = tuple(getattr(request, "member_variants", ()) or ())
    if not variants:
        return request.perturbation
    if not 0 <= member_id < len(variants):
        raise ValueError("member surface selection is outside the named roster")
    selected = dict(variants[member_id]["surface"])
    if selected == DEFAULTS:
        return None
    return {"kind": "surface-state", **selected}


def variant_configuration(raw, variant):
    """Override ordinary physics selectors through the existing config tables.

    The ordinary loader validates the complete resolved combination before
    preparation. No selector is translated into a separate scheme adapter.
    """
    changed = deepcopy(raw)
    physics = variant["physics"]
    if physics:
        changed.setdefault("shared", {}).update(physics)
        for domain in changed.get("domain", ()):
            # Explicit child values must not shadow a tree-wide member arm.
            for key, value in physics.items():
                if key in domain:
                    domain[key] = value
    return changed


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      default=lambda item: item.isoformat()).encode("utf-8")


# RunConfig geometry and clock fields stay in the source half. All other
# registered run fields belong to the member half. Unknown configuration
# fields stay source-bound, so adding a field cannot silently widen sharing.
SOURCE_RUN_FIELDS = frozenset({
    "nx", "ny", "nz", "dx", "dy", "ztop", "dt", "clock_dt", "run_seconds",
    "p_surf", "hybrid_opt", "etac", "specified", "periodic_x", "periodic_y",
})


@dataclass(frozen=True)
class PreparationBinding:
    source_key: str
    physics_tail: str
    #: Run selectors preparation never reads (the prepared cache's own
    #: ``PREPARATION_INERT_RUN_FIELDS``), applied when the member starts as
    #: the forecast's runtime overrides.  Not part of either key.
    start_selectors: tuple = ()

    @property
    def key(self):
        return hashlib.sha256(_canonical({"schema": "ensemble-preparation-v2",
            "source_key": self.source_key, "physics_tail": self.physics_tail})).hexdigest()


@functools.cache
def preparation_inert_run_fields():
    """RunConfig fields no preparation stage reads, by the prepared cache's own table.

    The prepared-cache comparison already drops them (a cache prepared
    under one value IS the cache every value runs from), and the forecast
    door applies them to a verified prepared state as runtime overrides
    (``prepared_single_domain_forecast._apply_runtime_run_overrides``).
    Every other RunConfig field stays bound: mp_physics, the PBL and
    surface-layer selectors, aer_init_opt and the land pair change
    prepared arrays (species, number closure, aerosol, soil columns).
    """
    from woof.ingest.prepared_cache import PREPARATION_INERT_RUN_FIELDS
    return frozenset(path.removeprefix("run.") for path in PREPARATION_INERT_RUN_FIELDS
                     if path.startswith("run."))


def _single_domain(raw, experiment):
    if experiment is not None:
        return len(experiment.domains) == 1
    return len(raw.get("domain", ()) or ()) <= 1


def _anomaly_binding(fetch, base_dir=None):
    """A roster member's anomaly declaration, by content.

    The anomaly is added after the horizontal step (woof.mapped_direct,
    ``build_forcing_time``), so fetch, decode and the horizontal step are
    the start's; only the column stages are the member's.
    """
    from pathlib import Path
    path = Path(str(fetch["anomaly"]))
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    try:
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    except OSError:
        return {"path": str(fetch["anomaly"])}


def preparation_binding_parts(trajectory_identity, raw, *, experiment=None, base_dir=None):
    """Separate immutable source composition from member initialization.

    The pair still binds every scientific table. Only registered run
    selectors leave the source half; geometry, vertical coordinates, fetch
    inputs and the complete time window remain there. A land arm can reuse
    composed source words, but cannot borrow another arm's prepared arrays.

    One prepared set per start (ens-startup share-prep): on a single
    domain, selectors preparation never reads leave both halves and are
    returned as ``start_selectors``; a roster anomaly declaration leaves
    the source half for the tail, so its members share the start's
    download, decode and horizontal step.
    """
    authority = deepcopy(raw)
    authority.pop("ensemble", None)
    inert = preparation_inert_run_fields() if _single_domain(raw, experiment) else frozenset()
    start = {}
    fetch = authority.get("fetch")
    anomaly = None
    if isinstance(fetch, dict) and fetch.get("anomaly"):
        anomaly = _anomaly_binding(fetch, base_dir)
        fetch.pop("anomaly")
    if experiment is not None:
        from woof.ingest.prepared_cache import prepared_domain_config_identity
        # Resolve inherited and explicit selectors through the same identity
        # reader the actual prepared-domain preflight binds.
        authority.pop("shared", None)
        authority.pop("domain", None)
        authority["resolved_domains"] = [prepared_domain_config_identity(domain)
                                           for domain in experiment.domains]
        authority["resolved_vertical"] = asdict(experiment.vertical)
    from woof.config import RunConfig
    tail_fields = {item.name for item in fields(RunConfig)} - SOURCE_RUN_FIELDS
    tail = {}

    def split(table, label):
        for key in tuple(table):
            if key in inert:
                start.setdefault(label, {})[key] = table.pop(key)
        selected = {key: table.pop(key) for key in tuple(table) if key in tail_fields}
        if selected:
            tail[label] = selected

    if experiment is None:
        split(authority.get("shared", {}), "shared")
        for number, domain in enumerate(authority.get("domain", ())):
            split(domain, f"domain-{number}")
    else:
        for number, domain in enumerate(authority["resolved_domains"]):
            split(domain.get("run", {}), f"domain-{number}")
            # These stamps are derived exclusively from member run selectors.
            for name in ("chem_table_identity", "orographic_sampling_contract"):
                if name in domain:
                    tail[f"domain-{number}.{name}"] = domain.pop(name)
    if anomaly is not None:
        tail["anomaly"] = anomaly
    return PreparationBinding(
        hashlib.sha256(_canonical({"schema": "ensemble-source-v1",
            "trajectory": trajectory_identity, "configuration": authority})).hexdigest(),
        hashlib.sha256(_canonical(tail)).hexdigest(),
        tuple(sorted((label, tuple(sorted(values.items(), key=lambda item: item[0])))
                     for label, values in start.items())))


def preparation_binding_key(trajectory_identity, raw, *, experiment=None):
    """Complete source plus physics/land binding for prepared-bank consumers."""
    return preparation_binding_parts(trajectory_identity, raw, experiment=experiment).key


def start_overrides(leader_experiment, member_experiment):
    """The member's runtime run overrides over the set ``leader_experiment`` prepared.

    Only fields in :func:`preparation_inert_run_fields`, read off the two
    loaded root domains; ``{}`` when the member starts exactly as its
    preparation's own config says.
    """
    leader, member = leader_experiment.root.run, member_experiment.root.run
    return {name: getattr(member, name) for name in sorted(preparation_inert_run_fields())
            if hasattr(member, name) and getattr(member, name) != getattr(leader, name)}


def surface_binding_key(surface):
    """Metadata words actually consumed by fixed GPU surface controls."""
    selected = {**DEFAULTS, **surface}
    # Signed scalar zero is an inactive SST offset on both initialization
    # paths, so it cannot manufacture another identity control.
    return tuple((name, struct.pack("<f", 0.0 if selected[name] == 0.0 else selected[name]).hex())
                 for name in OPTIONS)


def require_distinct_variants(raw, variants, *, experiments, trajectories=(), fetches=()):
    """Labels cannot turn identical ordinary initial states into extra members.

    ``fetches``: each member's own ``[fetch]`` table, when members name
    their own (a roster's member_fetches): two rows on one boundary run
    with different starts (the centre's HRRR blend and an RRFS blend) are
    different members.
    """
    previous = {}
    if len(experiments) != len(variants):
        raise ValueError("member diversity must be checked against every loaded member experiment")
    # The binding drops [ensemble] (the roster itself); dropping it before the
    # per-member copy keeps this check linear in members.
    raw = {key: value for key, value in raw.items() if key != "ensemble"}
    # One binding per (physics arm, loaded experiment object): members that
    # share a load and an arm share the key; ``experiments`` holds them alive.
    bound = {}
    for index, (variant, experiment) in enumerate(zip(variants, experiments)):
        arm = (_canonical(variant["physics"]), id(experiment))
        if arm not in bound:
            # The selectors a member applies at its start keep it distinct
            # although it shares the prepared arrays.
            parts = preparation_binding_parts(
                "shared-source", variant_configuration(raw, variant), experiment=experiment)
            bound[arm] = (parts.key, parts.start_selectors)
        key = (bound[arm], surface_binding_key(variant["surface"]))
        if trajectories:
            key = (key, trajectories[index].identity)
        if fetches:
            key = (key, _canonical({name: value for name, value in fetches[index].items()
                                    if name != "anomaly"}))
        if variant.get("wind"):
            key = (key, index)  # the member seed owns the actual offset
        if variant.get("anomaly"):
            key = (key, variant["anomaly"])
        if variant.get("seed") is not None:
            key = (key, "seed", variant["seed"])
        if key in previous:
            raise ValueError(f"member variants {previous[key]} and {variant['name']} select identical "
                             "land and surface states; repeating them would fabricate ensemble size")
        previous[key] = variant["name"]


__all__ = ["normalize_member_variants", "member_surface_options", "variant_configuration",
           "PreparationBinding", "preparation_binding_parts", "preparation_binding_key",
           "preparation_inert_run_fields", "start_overrides",
           "surface_binding_key", "require_distinct_variants"]

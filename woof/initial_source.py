"""A separately declared analysis for a mapped source's lateral forcing.

Source names select packaged tables. Decode, horizontal mapping and WRF-real
initialization remain the same operators used for every forcing frame.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile


REQUEST_SCHEMA = "gpuwm-initial-source-v1"
RECEIPT_SCHEMA = "gpuwm-initial-source-receipt-v1"

PAIRING_KEYS = frozenset({"initial_source", "boundary_cycle_offset_hours",
                          "boundary_lead_offset_hours", "boundary_cycle_fixed"})


def initial_source_inside(name):
    """The packaged mapped source an ``initial_source`` value reads: itself,
    or a blend row's inside source (:mod:`woof.initial_blend`)."""
    from woof.initial_blend import blend_row
    row = blend_row(name)
    return row["inside"] if row is not None else name


def boundary_fetch_request(table):
    """Resolve a forecast's nominal cycle to its boundary acquisition clock.

    Offsets are metadata, applied once before constructing fetch arguments or
    cache identities. Duration remains a duration after the first boundary lead.

    ``boundary_cycle_fixed = true`` makes the offset the boundary run itself
    (``woof domain --boundary-cycle``): the covering-lag search does not move
    it, and a run it does not reach is refused by name.  Breakage it prevents:
    a start credited "GFS 12Z" whose boundaries the search had quietly taken
    from the 18Z run, because 18Z also reached the end of the run.
    """
    from datetime import timedelta
    from woof.fetch import parse_cycle
    request = dict(table)
    cycle_offset = request.pop("boundary_cycle_offset_hours", 0)
    lead_offset = request.pop("boundary_lead_offset_hours", 0)
    fixed = request.pop("boundary_cycle_fixed", False)
    initial = request.pop("initial_source", None)
    # A roster member's anomaly changes the preparation, never the download;
    # the analysis' member and a local analysis inventory name the start only.
    request.pop("anomaly", None)
    request.pop("initial_member", None)
    request.pop("initial_inputs", None)
    initial_lead = request.pop("initial_lead_hours", None)
    for name, value in (("boundary_cycle_offset_hours", cycle_offset),
                        ("boundary_lead_offset_hours", lead_offset)):
        if type(value) is not int:
            raise ValueError(f"[fetch].{name} must be an integer number of hours")
    if type(fixed) is not bool:
        raise ValueError("[fetch].boundary_cycle_fixed must be true or false")
    if initial_lead is not None:
        if type(initial_lead) is not int or initial_lead < 0:
            raise ValueError("[fetch].initial_lead_hours must be a whole number of hours, 0 or more")
        if initial is None:
            raise ValueError("[fetch].initial_lead_hours is the forecast hour initial_source starts from, and this "
                             "run names no initial_source")
    if initial is not None:
        from woof.source_adapters import get_source_adapter
        if (not isinstance(initial, str)
                or get_source_adapter(initial_source_inside(initial)).packaged_profile is None):
            raise ValueError("[fetch].initial_source needs a packaged mapped source "
                             "or a blended start row (woof/data/initial-blends.v1.json)")
    if cycle_offset or lead_offset:
        lead = request.get("forecast_start_hour", 0)
        if type(lead) is not int or lead + lead_offset < 0:
            raise ValueError("boundary lead offset produces a negative or invalid forecast lead")
        if cycle_offset + lead_offset != 0:
            raise ValueError("boundary cycle and lead offsets must sum to zero to preserve the forecast start")
        lag = -cycle_offset
        if request.get("cycle") and request["cycle"] != "latest":
            moment = parse_cycle(str(request["cycle"]), request["source"])
            lag = (_named_lag(request, moment, lead, lag) if fixed
                   else _covering_lag(request, moment, lead, lag))
            request["cycle"] = (moment - timedelta(hours=lag)).strftime("%Y-%m-%dT%H")
        request["forecast_start_hour"] = lead + lag
    return request


def _named_lag(request, moment, lead, lag):
    """The named boundary run's lag, refused by name when that run does not
    publish this cycle or does not reach the end of the run."""
    from datetime import timedelta
    hours = request.get("hours")
    cycle = moment - timedelta(hours=lag)
    source = request["source"]
    from woof.fetch_routes import ladder_for, route_for
    from woof.source_adapters import source_for_cycle
    try:
        ladder = ladder_for(route_for(source_for_cycle(source, cycle)), cycle)
    except (KeyError, ValueError) as error:
        raise ValueError(
            f"the named boundary run {cycle:%Y-%m-%dT%H}Z of {source} is not a run "
            f"{source} publishes ({error}). Next: name one of its cycles with "
            "--boundary-cycle.") from None
    if isinstance(hours, int) and not isinstance(hours, bool) and lead + lag + hours > ladder[-1]:
        raise ValueError(
            f"the named boundary run {cycle:%Y-%m-%dT%H}Z of {source} reaches "
            f"f{ladder[-1]:03d}; this run needs f{lead + lag + hours:03d} (the start "
            f"is its f{lead + lag:03d}, then {hours} h). Next: name a later {source} "
            "run with --boundary-cycle, or shorten the run.")
    return lag


def _covering_lag(request, moment, lead, most):
    """The smallest boundary-cycle lag, 0..most hours, whose cycle reaches the window.

    The recipe's offset is the longest lag it allows, not a fixed one: the
    nominal cycle's own boundaries are used when they reach the end of the
    run, and an earlier (extended) cycle only where needed. Breakage this
    prevents: a fixed -3 h lag sent a 48 h run at 03, 09, 15 or 21Z to the
    previous 00, 06, 12 or 18Z cycle, which forecasts only through f021,
    while the nominal cycle itself reaches f051. With no lag that reaches,
    the recipe's own lag stands and the fetch's ladder refusal names it.
    """
    from datetime import timedelta
    hours = request.get("hours")
    if most <= 0 or isinstance(hours, bool) or not isinstance(hours, int):
        return most
    from woof.fetch_routes import ladder_for, route_for
    from woof.source_adapters import source_for_cycle
    for lag in range(most + 1):
        cycle = moment - timedelta(hours=lag)
        try:
            route = route_for(source_for_cycle(request["source"], cycle))
            if lead + lag + hours <= ladder_for(route, cycle)[-1]:
                return lag
        except (KeyError, ValueError):
            continue
    return most


def initial_fetch_request(table):
    """The separately named analysis, at the forecast's start valid time."""
    from datetime import timedelta
    from woof.fetch import parse_cycle
    if not table.get("initial_source") or table.get("initial_inputs"):
        # A local analysis inventory (initial_inputs) is read, not fetched.
        return None
    boundary_fetch_request(table)  # shared metadata validation
    moment = parse_cycle(str(table["cycle"]), table["source"]) + timedelta(
        hours=table.get("forecast_start_hour", 0))
    # A blended start fetches its inside source's analysis; the boundary
    # source's own start is already the first time of the boundary window.
    source = initial_source_inside(table["initial_source"])
    if table.get("initial_lead_hours") is not None:
        # The named run's own forecast valid at the start (an older HRRR run's f006), not the newest run's start.
        lead = int(table["initial_lead_hours"])
        cycle = _leading_cycle(source, moment, lead)
    else:
        cycle, lead = _start_cycle(source, moment)
    return {"source": source,
            "cycle": cycle.strftime("%Y-%m-%dT%H"), "hours": 0,
            "as_posted": False,
            # A producer that does not run at the start hour (RRFS runs every 3 h) starts from
            # its latest cycle's forecast valid at the start.
            **({"forecast_start_hour": lead} if lead else {}),
            # One member of an ensemble analysis (refs-gfs: an rrfs-ens member inside).
            **({"member": table["initial_member"]} if table.get("initial_member") is not None else {})}


def _start_cycle(source, moment):
    """The latest cycle SOURCE runs at or before MOMENT, and the lead from it to MOMENT.

    Breakage it prevents: an RRFS start at 04Z was asked as the 04Z cycle's
    analysis, which RRFS does not run ("04Z is not a cycle this producer
    runs"), so every RRFS start without a local inventory was refused at the
    door; the start is the 03Z cycle's one-hour forecast.  A source with no
    route row keeps the start hour as its cycle, as before.
    """
    from datetime import timedelta
    from woof import fetch_routes
    try:
        route = fetch_routes.table_route(source) or fetch_routes.route_for(source)
        hours = tuple(route.cycle_hours or ())
    except (KeyError, ValueError):
        return moment, 0
    if not hours:
        return moment, 0
    for lead in range(24):
        if (moment - timedelta(hours=lead)).hour in hours:
            return moment - timedelta(hours=lead), lead
    return moment, 0


def _leading_cycle(source, moment, lead):
    """SOURCE's run ``lead`` hours before MOMENT, refused by name when SOURCE runs no cycle then or that run does not
    publish the lead (before anything is fetched)."""
    from datetime import timedelta
    from woof import fetch_routes
    from woof.source_adapters import source_for_cycle
    cycle = moment - timedelta(hours=lead)
    try:
        route = fetch_routes.table_route(source) or fetch_routes.route_for(source_for_cycle(source, cycle))
        hours, ladder = tuple(route.cycle_hours or ()), fetch_routes.ladder_for(route, cycle)
    except (KeyError, ValueError):
        return cycle
    if hours and cycle.hour not in hours:
        raise ValueError(f"{source} runs no {cycle:%H}Z cycle ({cycle:%Y-%m-%dT%H}Z, {lead} h before the start); "
                         "name another [fetch].initial_lead_hours")
    if ladder and lead not in ladder:
        raise ValueError(f"the {cycle:%Y-%m-%dT%H}Z run of {source} publishes no f{lead:03d} (it reaches "
                         f"f{ladder[-1]:03d}); name a smaller [fetch].initial_lead_hours")
    return cycle


def write_initial_inputs(source, files, destination, *, supplements=None):
    """A ``gpuwm-initial-source-v1`` inventory of local analysis files (a roster ``analysis`` start).

    ``supplements`` maps a role of the source's packaged profile to files (a hex-global export frame is its
    own in-band surface).  Checked by :func:`read_initial_inputs` as every inventory is.
    """
    doc = _request_document({"schema": REQUEST_SCHEMA, "source": source,
                             "input_files": [str(Path(path).resolve()) for path in files],
                             "supplements": {role: [str(Path(path).resolve()) for path in paths]
                                             for role, paths in (supplements or {}).items()}})
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    read_initial_inputs(destination)
    return destination


def initial_blend_name(table):
    """The blend row a ``[fetch]`` table's ``initial_source`` names, or None."""
    from woof.initial_blend import blend_row
    name = (table or {}).get("initial_source")
    return name if blend_row(name) is not None else None


def initial_inputs_from_fetch(source, folder, destination, *, blend=None):
    """Translate the source table's acquisition handoff to the existing IC door."""
    import argparse
    from woof.prep_handoff import preparation_arguments_from_directory
    from woof.mapped_source import read_input_list
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--source", required=True)
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--input-list")
    parser.add_argument("--supplement", action="append", default=[])
    args, _ = parser.parse_known_args(preparation_arguments_from_directory(folder))
    if args.source != source:
        raise ValueError("initial acquisition handoff names a different source")
    inputs = list(args.input)
    if args.input_list:
        inputs.extend(str(path) for path in read_input_list(args.input_list))
    supplements = {}
    for binding in args.supplement:
        role, path = binding.split("=", 1)
        supplements.setdefault(role, []).append(str(Path(path).resolve()))
    doc = _request_document({"schema": REQUEST_SCHEMA, "source": source,
        "input_files": [str(Path(path).resolve()) for path in inputs],
        "supplements": supplements, **({"blend": blend} if blend else {})})
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    read_initial_inputs(destination)
    return destination


def initial_aerosol_donor(snapshot, boundary_met, cfg):
    """Prefer the analysis's complete pair; otherwise obey the boundary switch.

    With neither donor the existing initializer implements aer_init_opt and
    wif_input_opt, including its missing-climatology diagnostic.
    """
    from woof.ingest.analyzed_numbers import AEROSOL_NUMBER_FIELDS
    if all(name in snapshot.fields for name in AEROSOL_NUMBER_FIELDS):
        return None
    if (cfg.use_rap_aero_icbc and boundary_met is not None
            and all(name in boundary_met.fields for name in AEROSOL_NUMBER_FIELDS)):
        return boundary_met
    return None


def _sha(data):
    return hashlib.sha256(data).hexdigest()


# The profile a start reads where it is not the boundary run's own.  RRFS and
# RAP (wrfprs) publish cloud water, cloud ice, rain, snow and graupel on every
# pressure level, and since 3.0.20 their adapter rows read the five as well, so
# the edges carry what the start carries.  Breakage it prevents: the edges
# brought in no cloud and no rain, and every storm stopped at the edge.
# A REFS member (rrfs-ens, CONUS) publishes no condensate at all: its start
# takes the same cycle's deterministic RRFS companion's five, level for level
# (3.0.17).  Breakage it prevents: every ArWen REFS start, own or blended
# (refs-gfs), began with no cloud or rain, so the first map was empty under
# the storms and the first one to two hours were lost (17 Dec 2026 winter
# case: FSS20 27 km at +1 h 0.10 against 0.51 for the RRFS start).  Alaska,
# Hawaii and Puerto Rico members take it from the RRFS of their own map.
_INITIAL_STATE_PROFILES = {"rrfs": "rrfs-prslev-2dfld-state-grib2-v1",
                           "rap13": "rap-wrfprs-state-grib2-v1",
                           "rrfs-ens": "rrfs-ens-member-companion-condensate-grib2-v1",
                           "rrfs-ens-ak": "rrfs-ens-ak-member-companion-condensate-grib2-v1",
                           "rrfs-ens-hi": "rrfs-ens-hi-member-companion-condensate-grib2-v1",
                           "rrfs-ens-pr": "rrfs-ens-pr-member-companion-condensate-grib2-v1"}


def initial_state_profile(source):
    """The packaged profile a separate start of SOURCE reads by default; None keeps the adapter's own."""
    from woof.source_adapters import get_source_adapter
    try:
        return _INITIAL_STATE_PROFILES.get(get_source_adapter(str(source)).source_id)
    except ValueError:
        return None


def own_start_request(hints):
    """The start fetch of a run whose boundary source is also its start (no initial_source).

    A source whose start reads more than its edges do (a REFS member, whose
    cloud is lent by the deterministic run) starts from its boundary run's own
    first lead, the same files read with the state profile. None for every
    other source, whose start is the boundary window's first frame, and for a
    cycle not yet named ("latest").
    """
    from woof.source_adapters import get_source_adapter

    profile = initial_state_profile(hints.get("source"))
    if not profile or profile == get_source_adapter(str(hints["source"])).packaged_profile:
        return None
    if str(hints.get("cycle") or "latest") == "latest":
        return None
    request = boundary_fetch_request(hints)
    lead = request.get("forecast_start_hour", 0)
    return {"source": request["source"], "cycle": request["cycle"], "hours": 0,
            "as_posted": False, **({"forecast_start_hour": lead} if lead else {}),
            **({"transport": request["transport"]} if request.get("transport") else {}),
            # An ensemble member's start is that member's own first lead (REFS
            # m002 starts from m002).  Breakage it prevents: the start fetch
            # took the route's default member, so every REFS member but m001
            # would have started from m001 under its own edges.
            **({"member": request["member"]} if request.get("member") is not None else {})}


def _request_document(doc):
    """Validate declaration shape without requiring the original data files."""
    if (not isinstance(doc, dict)
            or set(doc) - {"blend", "initial_profile"} != {"schema", "source", "input_files", "supplements"}
            or doc["schema"] != REQUEST_SCHEMA):
        raise ValueError("initial inputs must declare schema, source, input_files and supplements")
    if not isinstance(doc["source"], str):
        raise ValueError("initial source must name a packaged source")
    if "initial_profile" in doc and (
            doc["source"] not in _INITIAL_STATE_PROFILES
            or doc["initial_profile"] != _INITIAL_STATE_PROFILES[doc["source"]]):
        raise ValueError("initial profile is not packaged for this source")
    if "blend" in doc:
        from woof.initial_blend import blend_row
        row = blend_row(doc["blend"])
        if row is None or row["inside"] != doc["source"]:
            raise ValueError("initial inputs name a blend row that does not read this source")
    if (not isinstance(doc["supplements"], dict)
            or any(not isinstance(k, str) or not k for k in doc["supplements"])):
        raise ValueError("initial supplements must map role names to path lists")
    for values in (doc["input_files"], *doc["supplements"].values()):
        if (not isinstance(values, list) or not values
                or any(not isinstance(v, str) or not v for v in values)):
            raise ValueError("initial input inventories must be nonempty path lists")
    return doc


def _is_sha256(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _evidence_name(name):
    # Check both path separators regardless of the host. A portable bundle
    # must not turn a harmless Unix filename into a path or drive on Windows.
    if (not isinstance(name, str) or not name or name in {".", ".."}
            or Path(name).name != name or any(c in name for c in ("\\", ":", "\x00"))):
        raise ValueError("initial analysis evidence must stay inside its evidence directory")
    return name


def _json_object(payload, label):
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError(f"initial analysis {label} must be an object")
    return value


def _decoder_digests(value):
    if (not isinstance(value, dict) or not value
            or any(not isinstance(role, str) or not role
                   or not isinstance(row, dict) or not _is_sha256(row.get("sha256"))
                   for role, row in value.items())):
        raise ValueError("initial analysis decoder inventory needs a SHA-256 for every binary")
    return {role: row["sha256"] for role, row in value.items()}


def read_initial_inputs(path):
    """Resolve one analysis inventory relative to its declaration."""
    path = Path(path).resolve()
    payload = path.read_bytes()
    doc = _request_document(json.loads(payload))
    from woof.source_adapters import get_source_adapter
    adapter = get_source_adapter(doc["source"])
    if adapter.packaged_profile is None:
        raise ValueError("initial source needs a packaged mapping for the shared mapped decoder")

    def paths(values):
        result = tuple((path.parent / v).resolve() for v in values)
        if len(set(result)) != len(result):
            raise ValueError("initial input inventory repeats a source file")
        for value in result:
            if not value.is_file():
                raise ValueError(f"initial source file is missing: {value}")
        return result

    # The layout variant (e.g. a hex export from a RUC run carries nine soil nodes) is chosen by the files, as the
    # full-source route does (source_cli._layout_variant); the initial-source route used the base profile only, so a
    # hex-global start from an hrrrv5 run was refused on soil_layers_stag (2026-12-10).
    from woof.source_authorities import packaged_variant_for_inputs
    primary = paths(doc["input_files"])
    profile = doc.get("initial_profile", _INITIAL_STATE_PROFILES.get(adapter.source_id, adapter.packaged_profile))
    return {
        "path": path, "payload": payload, "source": adapter.source_id,
        "profile": packaged_variant_for_inputs(profile, primary), "blend": doc.get("blend"),
        "primary": primary,
        "supplements": {role: paths(values) for role, values in doc["supplements"].items()},
    }


@dataclass
class InitialAnalysis:
    snapshot: object
    mapping: dict
    soil_layer_contract: object
    receipt: dict
    evidence: dict


@contextmanager
def decode_initial_analysis(request, *, output_parent, grids, valid_time,
                            workers=None, decoders=None, snow_choices=None, gfs_snow_convention=None):
    """Decode exactly one valid time and retain its portable authorities."""
    from woof.mapped_authoring import author_input_manifest
    from woof.mapped_composition import decode_composed_source, mapped_composition_receipt
    from woof.mapped_source import load_mapping
    from woof.source_authorities import (
        packaged_authorities, packaged_contributing_mappings, packaged_profile,
        packaged_provenance_files,
    )
    profile = packaged_profile(request["profile"])
    authorities = packaged_authorities(request["profile"])
    contributing = packaged_contributing_mappings(request["profile"])
    provenance = dict(packaged_provenance_files(request["profile"]))
    decoder_args = {k: (decoders or {}).get(k) for k in (
        "grib1_bridge", "grib2_inventory", "grib2_dump")}
    Path(output_parent).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".initial-", dir=output_parent) as folder:
        manifest = Path(folder) / "input-manifest.json"
        common = dict(primary_files=request["primary"],
                      supplement_files=request["supplements"],
                      provenance_files=provenance, contributing_mappings=contributing,
                      **decoder_args)
        author_input_manifest(manifest, mapping_path=authorities["mapping"],
                              composition_path=authorities["composition"], **common)
        manifest_bytes = manifest.read_bytes()
        bundle = decode_composed_source(
            authorities["composition"], authorities["mapping"],
            request["primary"], request["supplements"], provenance,
            input_manifest=manifest, input_manifest_sha256=_sha(manifest_bytes),
            contributing_mappings=contributing, scratch_destination=folder,
            # This role is exactly one analysis at the requested valid time,
            # checked below, rather than a complete lateral-boundary window.
            atmospheric_grids=grids, workers=workers, lead_batch=True,
            **decoder_args)
        try:
            snapshots = bundle.regular_snapshots()
            if hasattr(snapshots, "for_grids"):
                snapshots = snapshots.for_grids(grids)
            if gfs_snow_convention is not None and snow_choices is None:  # 3.0.19's word for the same choice
                from woof.ingest.snow_placement import SnowChoices
                snow_choices = SnowChoices(water=gfs_snow_convention)
            if hasattr(snapshots, "with_snow_choices"):
                snapshots = snapshots.with_snow_choices(snow_choices)
            times = getattr(snapshots, "valid_times", None)
            if times is None:
                times = tuple(s.valid_time for s in snapshots)
            if tuple(times) != (valid_time,):
                raise ValueError(
                    f"initial analysis must contain exactly {valid_time.isoformat()}, got {tuple(times)}")
            if request["path"].read_bytes() != request["payload"]:
                raise ValueError("initial input declaration changed during decode")
            composition_receipt = mapped_composition_receipt(bundle)
            evidence = {
                "request.json": request["payload"],
                "mapping.json": Path(authorities["mapping"]).read_bytes(),
                "composition.json": Path(authorities["composition"]).read_bytes(),
                "provenance.json": Path(authorities["provenance"]).read_bytes(),
                "input-manifest.json": manifest_bytes,
                "composition-receipt.json": (json.dumps(composition_receipt,
                    indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
            }
            for index, (_, value) in enumerate(sorted(contributing.items())):
                evidence[f"contributing-{index}.json"] = Path(value).read_bytes()
            for role, value in sorted(provenance.items()):
                if value != authorities["provenance"]:
                    evidence[f"{role}.json"] = Path(value).read_bytes()
            receipt = {
                "schema": RECEIPT_SCHEMA, "source": request["source"],
                "valid_time": valid_time.isoformat(),
                "evidence": {name: _sha(data) for name, data in sorted(evidence.items())},
            }
            yield InitialAnalysis(snapshots[0], load_mapping(authorities["mapping"]),
                                  bundle.soil_layer_contract, receipt, evidence)
        finally:
            bundle.close()


def write_initial_evidence(evidence_root, evidence):
    for name in evidence:
        _evidence_name(name)
    target = Path(evidence_root) / "initial"
    target.mkdir()
    for name, payload in evidence.items():
        (target / name).write_bytes(payload)


def validate_initial_evidence(prepared_root, receipt, *, valid_time):
    """Verify donor authorities without requiring the original raw data."""
    from woof.source_adapters import get_source_adapter
    from woof.source_authorities import (
        packaged_authority_sha256, packaged_contributing_provenance_sha256,
        packaged_contributing_sha256, packaged_profile,
    )
    required_receipt = {"schema", "source", "valid_time", "evidence", "aerosol_source"}
    if (not isinstance(receipt, dict)
            or not required_receipt <= set(receipt)
            or set(receipt) - required_receipt - {"boundary_head_preprocessing", "blend"}
            or receipt["schema"] != RECEIPT_SCHEMA
            or receipt["valid_time"] != valid_time
            or not isinstance(receipt["source"], str)
            or not isinstance(receipt["aerosol_source"], str)
            or receipt["aerosol_source"] not in {
                "initial-analysis", "boundary-analysis", "initialization-policy"}):
        raise ValueError("initial analysis receipt is incomplete or has another valid time")
    if "boundary_head_preprocessing" in receipt:
        phase = receipt["boundary_head_preprocessing"]
        if not isinstance(phase, dict) or phase.get("backend") not in ("cpu", "cuda"):
            raise ValueError("initial analysis boundary-head preprocessing must name a CPU or CUDA backend")
        try:
            json.dumps(phase, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("initial analysis boundary-head preprocessing contains invalid metadata") from error
    if "blend" in receipt:
        from woof.initial_blend import RECEIPT_SCHEMA as BLEND_RECEIPT, blend_row
        blend = receipt["blend"]
        row = blend_row(blend.get("blend")) if isinstance(blend, dict) else None
        if (row is None or blend.get("schema") != BLEND_RECEIPT
                or row["inside"] != get_source_adapter(receipt["source"]).source_id):
            raise ValueError("initial analysis blend receipt names no blend row of this source")
    adapter = get_source_adapter(receipt["source"])
    if adapter.packaged_profile is None:
        raise ValueError("initial analysis receipt does not name a packaged mapping")
    # The layout variant the preparation decoded with (read_initial_inputs picks it from the files) is named by the
    # composition the evidence carries; pin against that member of the family, as the full-source route does.
    from woof.source_authorities import packaged_variant_for_composition
    _evidence = receipt.get("evidence")
    profile_id = adapter.packaged_profile
    if isinstance(_evidence, dict) and isinstance(_evidence.get("composition.json"), str):
        profile_id = packaged_variant_for_composition(profile_id, _evidence["composition.json"])
    # A start decoded with the state profile (the default since 3.0.15, or
    # named on request before it) is pinned against that profile; one made
    # with the adapter's own profile still verifies against that.
    state = _INITIAL_STATE_PROFILES.get(adapter.source_id)
    if (state and isinstance(_evidence, dict)
            and _evidence.get("composition.json") == packaged_authority_sha256(state)["composition"]):
        profile_id = state
    pins = packaged_authority_sha256(profile_id)
    prepared = Path(prepared_root).resolve()
    root = (prepared / "source-evidence" / "initial").resolve()
    if not root.is_relative_to(prepared):
        raise ValueError("initial analysis evidence must stay inside its prepared directory")
    files = receipt["evidence"]
    required = {"request.json", "mapping.json", "composition.json", "provenance.json",
                "input-manifest.json", "composition-receipt.json"}
    contributing = {f"contributing-{index}.json": digest for index, (_, digest)
                    in enumerate(sorted(packaged_contributing_sha256(profile_id).items()))}
    required.update(contributing)
    # A contributor that carries its own provenance document is pinned to its
    # packaged bytes exactly as the primary one is. Breakage prevented: a
    # wrong vegetation donor provenance whose receipt digest was rewritten to
    # match passed this check, attributing the start to evidence nobody shipped.
    contributor_provenance = {
        f"{role}.json": digest for role, digest
        in sorted(packaged_contributing_provenance_sha256(profile_id).items())}
    required.update(contributor_provenance)
    if not isinstance(files, dict) or not required <= set(files):
        raise ValueError("initial analysis evidence inventory is incomplete")
    for name, digest in files.items():
        _evidence_name(name)
        if not _is_sha256(digest):
            raise ValueError(f"initial analysis evidence needs a SHA-256: {name}")
        path = (root / name).resolve()
        if path.parent != root or not path.is_file() or _sha(path.read_bytes()) != digest:
            raise ValueError(f"initial analysis evidence changed or is missing: {name}")
    for role in ("mapping", "composition", "provenance"):
        if files[f"{role}.json"] != pins[role]:
            raise ValueError(f"initial analysis {role} differs from its packaged authority")
    for name, expected in (*contributing.items(), *contributor_provenance.items()):
        if files[name] != expected:
            raise ValueError(f"initial analysis {name} differs from its packaged authority")
    manifest = _json_object((root / "input-manifest.json").read_bytes(), "input manifest")
    if any(manifest.get(f"{role}_sha256") != files[f"{role}.json"]
           for role in ("mapping", "composition")):
        raise ValueError("initial analysis input manifest binds different authorities")
    provenance = manifest.get("provenance")
    provenance_role = str(packaged_profile(profile_id)["provenance_role"])
    provenance_row = provenance.get(provenance_role) if isinstance(provenance, dict) else None
    if not isinstance(provenance_row, dict) or provenance_row.get("sha256") != files["provenance.json"]:
        raise ValueError("initial analysis input manifest binds different provenance")
    # The decode's manifest binds every composition provenance role: a role
    # with its own pinned document binds that document, every other role the
    # primary provenance (woof.source_authorities.packaged_provenance_files).
    bindings = _json_object((root / "composition.json").read_bytes(), "composition").get(
        "field_sources") or {}
    if not isinstance(bindings, dict) or any(not isinstance(b, dict) for b in bindings.values()):
        raise ValueError("initial analysis composition has unreadable field_sources")
    expected_rows = {str(binding.get("provenance_role")): files["provenance.json"]
                     for binding in bindings.values()}
    expected_rows[provenance_role] = files["provenance.json"]
    expected_rows.update({name[:-len(".json")]: files[name] for name in contributor_provenance})
    if (set(provenance) != set(expected_rows)
            or any(not isinstance(provenance[role], dict)
                   or provenance[role].get("sha256") != digest
                   for role, digest in expected_rows.items())):
        raise ValueError("initial analysis input manifest binds different provenance")
    from woof.mapped_composition import (
        INPUT_MANIFEST_SCHEMA, RECEIPT_SCHEMA as COMPOSITION_RECEIPT_SCHEMA,
        _canonical_sha256,
    )
    request = _request_document(json.loads((root / "request.json").read_bytes()))
    if get_source_adapter(request["source"]).source_id != adapter.source_id:
        raise ValueError("initial analysis declaration names another source")
    if "initial_profile" in request and request["initial_profile"] != profile_id:
        raise ValueError("initial profile differs from the declared source evidence")
    primary = manifest.get("primary_files")
    if (manifest.get("schema") != INPUT_MANIFEST_SCHEMA
            or not isinstance(primary, list) or not primary
            or len(primary) != len(request["input_files"])
            or any(not isinstance(row, dict) or not _is_sha256(row.get("sha256")) for row in primary)):
        raise ValueError("initial analysis manifest has no bound source inventory")
    supplements = manifest.get("supplements")
    if (not isinstance(supplements, dict) or set(supplements) != set(request["supplements"])
            or any(not isinstance(rows, list) or len(rows) != len(request["supplements"][role])
                   or any(not isinstance(row, dict) or not _is_sha256(row.get("sha256")) for row in rows)
                   for role, rows in supplements.items())):
        raise ValueError("initial analysis manifest has different or unbound supplements")
    composed = _json_object((root / "composition-receipt.json").read_bytes(), "composition receipt")
    if composed.get("schema") != COMPOSITION_RECEIPT_SCHEMA:
        raise ValueError("initial analysis composition receipt has another schema")
    content = {key: value for key, value in composed.items() if key != "receipt_content_sha256"}
    if composed.get("receipt_content_sha256") != _canonical_sha256(content):
        raise ValueError("initial analysis composition receipt content differs from its digest")
    for role, name in (("mapping", "mapping.json"), ("composition", "composition.json"),
                       ("input_manifest", "input-manifest.json")):
        identity = composed.get(role)
        if not isinstance(identity, dict) or identity.get("sha256") != files[name]:
            raise ValueError(f"initial analysis composition receipt binds a different {role}")
    if (type(composed.get("frame_count")) is not int or composed["frame_count"] != 1
            or composed.get("valid_times") != [valid_time]
            or not isinstance(composed.get("frames"), list) or len(composed["frames"]) != 1):
        raise ValueError("initial analysis composition receipt has another valid time or frame count")
    frame = composed["frames"][0]
    if (not isinstance(frame, dict) or not _is_sha256(frame.get("header_sha256"))
            or not _is_sha256(frame.get("terrain_sha256"))
            or type(frame.get("field_count")) is not int or frame["field_count"] <= 0):
        raise ValueError("initial analysis composition receipt has no bound frame")
    manifest_decoders, receipt_decoders = manifest.get("decoders"), composed.get("decoders")
    if _decoder_digests(manifest_decoders) != _decoder_digests(receipt_decoders):
        raise ValueError("initial analysis composition and manifest name different decoders")
    return receipt

"""Any packaged regional source onto the regular lat-lon WPS box the init and
boundary engines read: the second road of ``woof hex intermediate``.

The first road (:mod:`woof.hex.hrrr_intermediate`) drives HRRR's own native
decoder.  This one serves every source woof ships as a PACKAGED profile with
a table fetch route -- ECCC's HRDPS 2.5 km and RDPS 10 km (rotated lat-lon),
and any later regional row -- with no per-model code:

1. **fetch** -- ``woof fetch --source ROW`` over the cycle's hours (the
   route table names the objects, the hosts and the composed per-lead files);
2. **compose + resample** -- ``woof source-intermediate --fetch-dir
   --target-latlon``: the mapped engine composes the fetch once, decoding the
   atmosphere over the box's window only, rotates grid-relative winds to the
   earth basis, and writes one WPS v5 file per hour on the box (bilinear over
   finite corners, nearest for the land mask and sea ice, soil carried to
   coasts).  No weather array enters Python.

What a row needs is a row: ``woof.fetch_routes`` knows the source and its
``woof.source_adapters`` adapter names a packaged profile.  The init-source
table row (``data/init-sources.v1.json``, ``coverage: limited_area``) states
the first-guess level counts the receipt here is checked against.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

PACKAGED_SCHEMA = "gpuwm-hex.packaged-intermediate/v1"


def handles(name: str) -> bool:
    """Whether ``name`` is a packaged source with a table fetch route."""

    try:
        from woof import fetch_routes
        from woof.source_adapters import get_source_adapter
    except ImportError:
        return False
    try:
        if fetch_routes.table_route(name) is None:
            # An alias of a table row (refs, refs-member for rrfs-ens) names the row's own engine route.
            name = source_table_row(name)["engine_source_id"]
            if fetch_routes.table_route(name) is None:
                return False
        return bool(getattr(get_source_adapter(name), "packaged_profile", None))
    except Exception:  # an unknown name is simply not this road's
        return False


def source_table_row(source: str) -> dict[str, Any]:
    from .init_sources import load_table, resolve_source
    return resolve_source(load_table(), source, coverage="limited_area")


def coverage_window(row: dict[str, Any]):
    """Geometry declared by a row, available before a mesh or download exists."""
    from woof import source_coverage
    spec = dict(row.get("coverage_window") or {})
    if not spec:
        return None
    family = spec.pop("family")
    kinds = {"lambert_conformal": source_coverage.LambertGridWindow,
             "latitude_longitude": source_coverage.RegularLatLonWindow,
             "polar_stereographic": getattr(source_coverage, "PolarStereographicWindow", None),
             "mercator": getattr(source_coverage, "MercatorWindow", None)}
    if family not in kinds:
        raise ValueError(f"unknown coverage window family {family!r}")
    if kinds[family] is None:
        # The polar-stereographic and Mercator windows (RRFS Alaska, Hawaii,
        # Puerto Rico) arrived with the engine's rrfs-ens-ak/-hi/-pr routes.
        from woof import __version__
        raise ValueError(f"a {family} coverage window needs woof 3.0.13 or later; this install has "
                         f"woof {__version__}")
    return kinds[family](**spec)


def coverage_refusal(row: dict[str, Any], centre: tuple[float, float], radius_km: float,
                     *, margin_km: float = 0.0) -> str | None:
    """Check a spherical region before mesh work, using its row's finite map.

    Breakage: a limited-area start otherwise downloads and builds a mesh before
    case 7 finds cells for which the input has no meteorology.
    """
    import numpy as np
    window = coverage_window(row)
    if window is None:
        return None
    angle = (float(radius_km) + float(margin_km)) / 6371.229
    if angle < 0 or not np.isfinite(angle):
        raise ValueError("coverage radius must be finite and nonnegative")
    bearing = np.linspace(0, 2 * np.pi, 1441)
    lat0, lon0 = np.radians(centre)
    lat = np.arcsin(np.sin(lat0) * np.cos(angle) + np.cos(lat0) * np.sin(angle) * np.cos(bearing))
    lon = lon0 + np.arctan2(np.sin(bearing) * np.sin(angle) * np.cos(lat0),
                           np.cos(angle) - np.sin(lat0) * np.sin(lat))
    lat = np.append(np.degrees(lat), centre[0])
    lon = np.append(np.degrees(lon), centre[1])
    if not window.outside(lat, lon).any():
        return None
    if hasattr(window, "grid"):
        grid = window.grid()
        x, y = grid.latlon_to_ij(lat, lon)
        edge_lat, edge_lon = grid.ij_to_latlon(np.clip(x, 1, window.nx), np.clip(y, 1, window.ny))
        a, b, c, d = map(np.radians, (lat, lon, edge_lat, edge_lon))
        distance = 2 * 6371.229 * np.arcsin(np.minimum(1, np.sqrt(
            np.sin((a-c)/2)**2 + np.cos(a)*np.cos(c)*np.sin((b-d)/2)**2)))
        overshoot = max(1, round(float(distance.max())))
    else:
        overshoot = max(1, round(float(radius_km)))
    label = row.get("coverage_label", row.get("display_name", row["id"]) + "'s map")
    return (f"This region reaches past {label} by about {overshoot} km. "
            "Move it inside the map or start from GFS.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _member_matches(request: dict[str, Any], member) -> bool:
    """Whether a fetch request is the member asked for: ``m003``, ``3`` and ``003`` all name member 3; no member asked
    matches only a fetch that named none."""
    given = request.get("member")
    if member is None:
        return given in (None, "")
    if given in (None, ""):
        return False
    import re
    match = re.fullmatch(r"[a-z]*0*(\d+)", str(given).strip().lower())
    return match is not None and int(match.group(1)) == int(member)


def _fetch_complete(grib_dir: Path, source: str, cycle, hours: tuple[int, ...], profile=None,
                    member=None) -> bool:
    """Whether ``grib_dir`` already holds this fetch: the source, cycle, every hour, the record profile and the member.

    THE BREAKAGE THE MEMBER PREVENTS: an ensemble's members share nothing but a source and a cycle, so a work dir
    reused for another member (or a shared grib dir) would compose member 1's files as member 3."""
    manifest = grib_dir / "fetch-manifest.json"
    if not manifest.is_file():
        return False
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    request = document.get("request") or {}
    return (document.get("complete", True) and request.get("source") == source
            and str(request.get("cycle", "")).startswith(cycle.strftime("%Y-%m-%dT%H"))
            and set(hours) <= set(int(lead) for lead in request.get("leads") or ())
            and (not profile or request.get("record_profile") == profile)
            and _member_matches(request, member))


#: --start-condensate words: ``source`` (as published) or ``companion`` (the row's declared companion lends its
#: cloud and precipitation to the start).
CONDENSATE_CHOICES = ("source", "companion")
#: The engine's name for the member compose that rrfs-ens needs (woof.source_intermediate.MEMBER_COMPOSE).
MEMBER_COMPOSE = "gpuwm-member-compose-v1"


def older_gpuwm(minimum: str) -> str | None:
    """This install's woof version when it is older than ``minimum``, else None."""
    import re
    try:
        import woof
        version = str(getattr(woof, "__version__", "0"))
    except ImportError:
        version = "(none)"

    def numbers(text: str) -> tuple[int, ...]:
        return tuple(int(part) for part in re.findall(r"\d+", text.split("+")[0])[:3])

    return None if numbers(version) >= numbers(str(minimum)) else version


def engine_minimum_refusal(row: dict[str, Any]) -> str | None:
    """The sentence when this install's woof is older than the row's ``intermediate.engine_minimum`` (a generated row's
    ``generation.engine_minimum``), else None.

    THE BREAKAGE THIS PREVENTS: woof before 3.0.13 composes a REFS member with the wrong WPS map source (the producer
    init refuses its soil), reads no companion from the fetch manifest and composes every lead at once (52-56 GB, killed);
    a run on it downloaded and built its mesh before failing."""
    if row.get("generation"):
        from .init_sources import generated_engine_refusal
        return generated_engine_refusal(row)
    minimum = (row.get("intermediate") or {}).get("engine_minimum")
    version = older_gpuwm(minimum) if minimum else None
    if version is None:
        return None
    try:
        # An engine branch that carries the member compose before its version is bumped says so by name
        # (contract correction, engine-member-compose 2026-12-07T10:30Z).
        from woof import source_intermediate
        if getattr(source_intermediate, "MEMBER_COMPOSE", None) == MEMBER_COMPOSE:
            return None
    except Exception:  # noqa: BLE001 - an engine without the module has no member compose either
        pass
    return (f"{row['id']} needs woof {minimum} or later for the member compose; "
            f"this install has woof {version}")


def condensate_profile(row: dict[str, Any], condensate: str = "source") -> str | None:
    """The record and composition profile a start takes for ``--start-condensate``; refuses a row with no companion."""
    if condensate not in CONDENSATE_CHOICES:
        raise ValueError(f"--start-condensate {condensate!r} is not one of {CONDENSATE_CHOICES}")
    spec = row.get("intermediate") or {}
    if condensate == "source":
        return spec.get("profile")
    companion = (spec.get("condensate") or {}).get("companion")
    if not companion:
        from .hrrr_intermediate import IntermediateRefusal
        raise IntermediateRefusal(f"--start-condensate companion: {row['id']} has no companion that carries "
                                  "cloud and precipitation")
    return companion


def _route_prep(engine_source: str) -> dict[str, Any]:
    """The engine route's prep block (member identity, companion supplements), or {}."""
    try:
        from woof import fetch_routes
        route = fetch_routes.table_route(engine_source)
    except Exception:  # an engine without the route: nothing declared
        return {}
    from collections.abc import Mapping
    prep = getattr(route, "prep", None)
    return dict(prep) if isinstance(prep, Mapping) else {}


def fetch_argv(row: dict[str, Any], cycle, hours: tuple[int, ...], grib_dir: Path, *, member=None,
               lead_hours: int = 0, profile: str | None = None, source_cache: Path | None = None) -> list[str]:
    """``woof fetch`` for a packaged row's hours (absolute leads of the cycle), shared by the stage and the
    regional door's download beside the mesh. A series from lead L starts the fetch at L (--forecast-start-hour)
    instead of downloading the cycle's earlier hours; a member is named by its tag (m003)."""
    source = row["engine_source_id"]
    start = int(hours[0]) if int(lead_hours) else 0
    argv = [sys.executable, "-m", "woof.cli", "fetch", "--source", source,
            "--cycle", cycle.strftime("%Y-%m-%dT%H"), "--hours", str(int(hours[-1]) - start), "--out", str(grib_dir)]
    if start:
        argv += ["--forecast-start-hour", str(start)]
    if member is not None:
        from .member_spec import member_tag
        argv += ["--member", member_tag(row, int(member))]
    if profile:
        argv += ["--record-profile", profile]
    if source_cache is not None and _route_prep(source).get("extra_supplements"):
        # Only a route that fetches a declared companion has objects to share between members.
        argv += ["--companion-cache", str(Path(source_cache).expanduser().absolute())]
    return argv


#: The engine's startup banner (``woof fetch: gpuwm 3.0.13 -- installed wheel at ...``): it carries the refusal
#: prefix but is not a refusal.
_ENGINE_BANNER = re.compile(r"^woof \S+ -- (?:installed wheel|editable source|source tree) at ")


def _engine_sentence(log_text: str, command: str) -> str | None:
    """The engine's own one-line refusal (``woof fetch: ...``) from its log, so the door says what the engine said.

    THE BREAKAGE THIS PREVENTS (2026-12-07): with no network the fetch wrote no
    ``woof fetch:`` refusal, only its retries, and the door's whole answer was the engine's version banner
    ("gpuwm 3.0.12 -- editable source at ..."), which every install prints; the banner is skipped, so the door
    names the failed fetch and its log."""
    marker = f"woof {command}: "
    return next((line.strip()[len(marker):] for line in reversed(log_text.splitlines())
                 if line.strip().startswith(marker) and not _ENGINE_BANNER.match(line.strip()[len(marker):])), None)


def _target_support(target_basis, box: str, out_dir: Path) -> tuple[Path, str] | None:
    """Seal the reader's mesh and lattice; Rust derives its cell and edge stencils."""
    basis = target_basis or {}
    mesh = basis.get("from_grid")
    if not mesh and basis.get("from_plan"):
        plan = json.loads(Path(basis["from_plan"]).read_text(encoding="utf-8"))
        mesh = (plan.get("cull") or {}).get("grid")
    if not mesh:
        return None  # a box without a mesh still requires every rectangle point
    mesh = Path(mesh).resolve(strict=True)
    path = out_dir / "target-support.json"
    document = {"schema": "rw-wps.mesh-support.v1", "consumer": "mpas-case7-f32",
                "target_latlon": box, "mesh": {"path": str(mesh), "sha256": _sha256(mesh)}}
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path, _sha256(path)


def build_packaged_intermediates(
    *, source: str, grib_dir: Path, cycle, hours: tuple[int, ...], target, out_dir: Path,
    workers: int, prefix: str = "MET", target_basis: dict[str, Any] | None = None,
    log: Callable[[str], None] = print, physics_suite: str | None = None,
    soil_set: str | None = None, member: int | None = None, lead_hours: int = 0,
    condensate: str = "source", source_cache: Path | None = None,
) -> dict[str, Any]:
    """Fetch and compose a packaged row's hours onto the box.

    ``hours`` are absolute leads of ``cycle``, contiguous from ``lead_hours`` (a time-lagged start from lead L reads
    L, L+1, ...); one hour alone is a start at any lead. ``member``: the GRIB member number of an ensemble row (REFS:
    1-5), fetched by its tag and sealed into the compose. ``condensate``: ``source`` (as published) or ``companion``
    (the row's companion lends cloud and precipitation). ``source_cache``: a fetch cache shared between members for
    the companion objects of one cycle and lead."""
    from .hrrr_intermediate import IntermediateRefusal, INTERMEDIATE_SCHEMA

    out_dir = Path(out_dir).expanduser().absolute()
    grib_dir = Path(grib_dir).expanduser().absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob(f"{prefix}:*")):
        raise IntermediateRefusal(f"{out_dir} holds intermediate hours; pass a fresh --out-dir so the receipt "
                                  "cannot describe an earlier run")
    # One hour alone is a start (a blend's inside half at a lead, e.g. a time-lagged member from the cycle 6 h
    # earlier) and leaves no boundary interval to miss. THE BREAKAGE (30 Nov 2026): `init-source --source rrfs-gfs
    # --cycle 2026-11-27T00 --lead-hours 6` asked this door for hour 6 alone and was refused here, after the whole GFS
    # half had run, so no lagged RRFS-GFS start could be built. A series still starts at 0 and stays contiguous.
    lead_hours = int(lead_hours or 0)
    if lead_hours < 0:
        raise IntermediateRefusal(f"--lead-hours {lead_hours} is negative; choose a posted start lead")
    single_start = len(hours) == 1 and hours[0] >= lead_hours
    if not hours or (not single_start and (hours != tuple(range(hours[0], hours[-1] + 1))
                                           or hours[0] != lead_hours)):
        raise IntermediateRefusal(("a packaged source writes the cycle's hours from 0, contiguous; " if not lead_hours
                                   else f"a packaged source writes the cycle's hours from the start lead {lead_hours}, "
                                        "contiguous; ")
                                  + f"{list(hours)} would leave a boundary interval with no file")
    from .init_sources import Cycle, admit_cycle, template_context
    from .hrrr_intermediate import soil_set_for_suite
    row = source_table_row(source)
    source = row["engine_source_id"]
    refusal = engine_minimum_refusal(row)
    if refusal:
        raise IntermediateRefusal(refusal)
    admit_cycle(row, cycle)
    if member is not None or row.get("members") is not None:
        # The member is checked against the row's declared members before any byte moves (an ensemble row with no
        # member is refused in the init door's words: "... is an ensemble; pass --member").
        from datetime import timezone
        when = cycle if cycle.tzinfo else cycle.replace(tzinfo=timezone.utc)
        template_context(Cycle(when), row, None if member is None else int(member))
    spec = row.get("intermediate") or {}
    profile = condensate_profile(row, condensate)
    soil_set = soil_set or soil_set_for_suite(row, physics_suite)
    stages: dict[str, float] = {}
    started = time.perf_counter()
    if not _fetch_complete(grib_dir, source, cycle, hours, profile, member):
        grib_dir.mkdir(parents=True, exist_ok=True)
        argv = fetch_argv(row, cycle, hours, grib_dir, member=member, lead_hours=lead_hours, profile=profile,
                          source_cache=source_cache)
        log(f"FETCH {' '.join(argv[3:])}")
        with (out_dir / "fetch.log").open("w", encoding="utf-8") as handle:
            if subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT).returncode:
                said = _engine_sentence((out_dir / "fetch.log").read_text(encoding="utf-8", errors="replace"), "fetch")
                raise IntermediateRefusal(said or f"woof fetch --source {source} failed; see {out_dir / 'fetch.log'}")
    stages["fetch_s"] = time.perf_counter() - started
    box = f"{target.south!r},{target.west!r},{target.dlat!r},{target.dlon!r},{target.nx},{target.ny}"
    work = out_dir / "work"
    argv = [sys.executable, "-m", "woof.cli", "source-intermediate", "--source", source,
            "--fetch-dir", str(grib_dir), "--target-latlon", box, "--out-dir", str(out_dir),
            "--prefix", prefix, "--work-dir", str(work), "--workers", str(max(1, int(workers)))]
    support = _target_support(target_basis, box, out_dir)
    if support is not None:
        path, digest = support
        argv += ["--target-support", str(path), "--target-support-sha256", digest]
    argv += ["--soil-set", soil_set]
    if profile:
        argv += ["--profile", profile]
    if member is not None:
        argv += ["--member", str(int(member))]
        identity = _route_prep(source).get("member_prep")
        if identity:
            # The member is sealed into the compose's input manifest under the route's own member policy.
            argv += ["--member-identity", str(identity)]
    for hour in hours:
        argv += ["--valid-time", f"{cycle.replace(minute=0, second=0) + _hours(hour):%Y-%m-%dT%H:%M:%S}"]
    log(f"COMPOSE {source} over the {target.nx} x {target.ny} box, {len(hours)} hours")
    middle = time.perf_counter()
    completed = subprocess.run(argv, capture_output=True, text=True)
    (out_dir / "source-intermediate.log").write_text(completed.stderr + completed.stdout, encoding="utf-8")
    if completed.returncode:
        prefix_text = "woof source-intermediate: "
        plain = next((line[len(prefix_text):] for line in reversed(completed.stderr.splitlines())
                      if line.startswith(prefix_text)), None)
        raise IntermediateRefusal(plain or f"Could not prepare {source}; see {out_dir / 'source-intermediate.log'}")
    stages["compose_export_s"] = time.perf_counter() - middle
    written = json.loads(completed.stdout.splitlines()[-1])["written"]
    if support is not None:
        document = json.loads(support[0].read_text(encoding="utf-8"))
        mesh = document["mesh"]
        if _sha256(support[0]) != support[1] or _sha256(Path(mesh["path"])) != mesh["sha256"]:
            raise IntermediateRefusal("The mesh support changed while preparing the source; run the region again")
        for item in written:
            export = json.loads(Path(item["receipt"]).read_text(encoding="utf-8"))
            authenticated = export.get("target_support") or {}
            if (authenticated.get("contract_sha256") != support[1]
                    or authenticated.get("mesh_sha256") != mesh["sha256"]):
                raise IntermediateRefusal("The source export did not authenticate this mesh's support")
    # The composed frameset is spent once every hour is written (it holds the
    # whole source grid's surface planes); the receipts name what it was.
    shutil.rmtree(work / "composed", ignore_errors=True)
    files = []
    for item in written:
        path = Path(item["output"]["path"])
        files.append({"path": str(path), "valid_time": item["valid_time"], "bytes": path.stat().st_size,
                      "sha256": _sha256(path), "export_receipt": item["receipt"]})
    levels = {item["nfglevels"] for item in written}
    soil = {item["nfgsoillevels"] for item in written}
    if len(levels) != 1 or len(soil) != 1:
        raise IntermediateRefusal(f"{source}'s hours disagree on their first-guess levels ({levels}, {soil})")
    receipt = {
        "schema": INTERMEDIATE_SCHEMA,
        "road": PACKAGED_SCHEMA,
        "source": source,
        "cycle": f"{cycle:%Y-%m-%d_%H:%M:%S}",
        "hours": list(hours),
        "grib_dir": str(grib_dir),
        "physics_suite": physics_suite, "soil_set": soil_set, "profile": profile,
        "member": None if member is None else int(member),
        "member_tag": None if member is None else template_context_tag(row, int(member)),
        "lead_hours": lead_hours, "condensate": condensate, "engine_version": _engine_version(),
        "target": target.as_dict(),
        "target_basis": dict(target_basis or {}),
        "stages": {**stages, "parallelism": f"mapped engine, {max(1, int(workers))} workers"},
        "files": files,
        "levels": {"count": next(iter(levels)), "init_switches": {"--nfglevels": next(iter(levels), row["first_guess"]["nfglevels"]), "--nfgsoillevels": soil.pop()}},
        "argv": argv,
    }
    path = out_dir / "intermediate-receipt.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8", newline="\n")
    log(f"RECEIPT {path}")
    return receipt


def template_context_tag(row: dict[str, Any], member: int) -> str:
    from .member_spec import member_tag
    return member_tag(row, member)


def _engine_version() -> str | None:
    try:
        import woof
        return str(getattr(woof, "__version__", None))
    except ImportError:
        return None


def _hours(hour: int):
    from datetime import timedelta
    return timedelta(hours=int(hour))


__all__ = ["CONDENSATE_CHOICES", "PACKAGED_SCHEMA", "build_packaged_intermediates", "condensate_profile",
           "engine_minimum_refusal", "fetch_argv", "handles"]

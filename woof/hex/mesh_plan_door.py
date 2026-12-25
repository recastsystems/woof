"""``woof hex mesh-plan`` -- ask a resolution spec every question before building.

WHY THIS DOOR EXISTS.  ``mesh-check`` validates a mesh that already exists.
Until this leg there was nothing to ask about a mesh that does NOT exist yet,
so the only way to find out whether a spec was buildable was to build it --
and ``rw_mpas_mesh --dry-run``, the thing that looks like the answer, sizes
without applying the build's gates.  Measured 2026-08-28 on this desktop:
one design sized clean and was refused 87 ms later by the build's pre-run
arithmetic; a second sized clean, cleared that gate, relaxed 217,621 cells
over **1,251 s** and was then refused on the 200 m shortest-dual-edge floor
at edge 562175 (36.8 m over an 886 m dcEdge), with no grid written.  The
report that opened this lane measured the same pair at 711 s on another box.

``--point LAT,LON`` (:mod:`woof.hex.mesh_point`) writes the spec itself --
the registered 937.5 m ladder moved to the point -- prices its CULL against
the named card on the one admission surface, and with ``--generate``
builds, admits, registers (a runtime row beside the mesh) and culls it.

This leg costs about a fifth of a second and answers three things:

* what the spec costs -- cells, and the device footprint when a card is named;
* every gate the build applies that a SPEC decides, applied here, so a spec
  the build would refuse is refused here first, with the remedy in numbers;
* every gate the build applies that a spec does NOT decide, named, with the
  quantities that decide it and the earliest point at which it can be known.

The third list is not an apology.  A sizing path that silently omits a gate
is how a user spends twenty minutes to learn something; a sizing path that
says which gate it cannot evaluate, and why, spends nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import MpasPortError


def _finite(value: Any) -> Any:
    """The value with every non-finite float (inf, -inf, nan) as None, so the receipt is standard JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def receipt_json(receipt: Mapping[str, Any], **kwargs: Any) -> str:
    """A door receipt as standard JSON: a number with no finite value is written null.

    THE BREAKAGE THIS PREVENTS: a uniform global spec (no regions) has a steepest gradient of 0 %/cell, so its
    transition band is ln 2 / ln 1 = inf cells, and json.dumps wrote the bare token ``Infinity`` into
    global-vr-receipt.json. That is not JSON: strict readers (JavaScript's JSON.parse, jq, the published copy
    of a run's receipt) refused the whole file, so every uniform-global run's receipt was withheld from its user
    (the recorded run, uniform 15 km, hex 0.4.14, 2026-11-07). The in-memory receipt keeps the float; only the
    written text changes, and only where a value was non-finite.
    """
    return json.dumps(_finite(receipt), allow_nan=False, **kwargs)


def _load(path: Path) -> Mapping[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise MpasPortError(
            f"--spec {path} cannot be read: {error}. A resolution spec is the "
            "one input this leg has; there is no default that would name a "
            "file that exists"
        ) from error
    try:
        spec = json.loads(text)
    except json.JSONDecodeError as error:
        raise MpasPortError(f"--spec {path} is not valid JSON: {error}") from error
    if not isinstance(spec, dict) or "background_km" not in spec:
        raise MpasPortError(
            f"--spec {path} carries no background_km, so it is not a "
            "resolution spec. The shape is "
            '{"background_km": KM, "regions": [{"shape": {...}, '
            '"spacing_km": KM, "transition_cells": N}]}'
        )
    return spec


def _band(edge: Mapping[str, Any]) -> str:
    pair = edge.get("predicted_shortest_dual_edge_m")
    if not pair:
        return "not predicted"
    low, high = pair
    return f"{low:.1f} to {high:.1f} m"


def _nearest(edge: Mapping[str, Any], count: int = 2) -> list[str]:
    """The measured rows closest in finest spacing, so a verdict has evidence."""

    finest = edge.get("finest_requested_spacing_km") or 0.0
    samples = edge.get("measured_samples") or []
    if finest <= 0.0 or not samples:
        return []
    ordered = sorted(
        samples, key=lambda row: abs(math.log(row["finest_km"] / finest))
    )
    return [
        f"      measured          {row['label']}: {row['finest_km']:g} km finest, "
        f"{row['min_dv_edge_m']:.1f} m shortest dual edge, "
        f"{'emitted' if row['emitted'] else 'REFUSED'}"
        for row in ordered[:count]
    ]


def _report(spec: Mapping[str, Any], receipt: Mapping[str, Any]) -> list[str]:
    gates = receipt.get("gates_applied_by_hexcore") or {}
    band = gates.get("transition_band") or {}
    edge = gates.get("short_dual_edge_floor") or {}
    name = spec.get("name") or "(unnamed spec)"
    if receipt.get("geometry") == 2:
        ramp = receipt.get("ramp") or {}
        lines = [
            f"mesh-plan: {name}",
            f"  cells            {receipt.get('predicted_cells', float('nan')):,.0f} "
            "(the generator's own count under geometry 2, the ramp it will build)",
            f"  generator        geometry 2: {ramp.get('regions_asked', 0)} region(s) asked, "
            f"{ramp.get('ladder_rings_replaced', 0)} of them halving rings replaced by the ramp; no mesh is "
            f"written with an obtuse triangle",
        ]
        if receipt.get("card"):
            lines.append(f"  footprint        {receipt.get('footprint_mib'):,.1f} MiB on {receipt['card']}"
                         if receipt.get("footprint_mib") is not None else f"  card             {receipt['card']}")
        return lines
    lines = [
        f"mesh-plan: {name}",
        f"  cells            {receipt.get('predicted_cells', float('nan')):,.0f} "
        "(the generator's own sizing integral)",
    ]
    if receipt.get("card"):
        lines.append(
            f"  footprint        {receipt.get('footprint_mib'):,.1f} MiB on "
            f"{receipt['card']}"
        )
    else:
        lines.append(
            "  footprint        not sized: no --card, and the fixed term is a "
            "property of the part"
        )
    lines.extend([
        "",
        "  GATES THIS SPEC DECIDES, applied here:",
        f"    transition band   PASS  {band.get('steepest_gradient_percent_per_cell', float('nan')):.4f} "
        f"%/cell -> {band.get('band_cells', float('nan')):.2f} cells "
        f"(floor {band.get('band_cells_floor', float('nan')):.0f}, ceiling "
        f"{band.get('gradient_percent_per_cell_ceiling', float('nan')):.4f} %/cell)",
        "",
        "  GATES ONLY A BUILD DECIDES, named rather than skipped:",
        f"    shortest dual edge  {str(edge.get('verdict', 'unknown')).upper()}",
        f"      limit             {edge.get('limit_m', float('nan')):.0f} m "
        f"({edge.get('gate', 'unknown gate')})",
        f"      predicted         {_band(edge)} at a "
        f"{edge.get('finest_requested_spacing_km', float('nan')):g} km finest "
        f"spacing, over {edge.get('prediction_samples', 0)} measured meshes",
        f"      why not decidable {edge.get('why_not', '')}",
        f"      basis             {edge.get('prediction_basis', '')}",
    ])
    lines.extend(_nearest(edge))
    lines.extend([
        f"      earliest known    {edge.get('earliest_this_can_be_known', '')}",
        f"      to clear it       {edge.get('if_it_refuses_change', '')}",
    ])
    return lines


def latest_gfs_cycle(hours: int = 24) -> str:
    """The newest GFS cycle whose hour ``hours`` is posted on the public bucket, ``YYYY-MM-DDTHH``."""
    import datetime as _dt
    import urllib.error
    import urllib.request
    from .hillclimb import bench_truth
    from .hillclimb.bench_common import USER_AGENT

    now = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    cycle = now.replace(hour=now.hour - now.hour % 6)
    for _ in range(12):
        request = urllib.request.Request(bench_truth.gfs_url(cycle, hours) + ".idx", method="HEAD",
                                         headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=30):
                return f"{cycle:%Y-%m-%dT%H}"
        except urllib.error.HTTPError:
            cycle -= _dt.timedelta(hours=6)
    raise MpasPortError(f"no GFS cycle of the last three days has its hour {hours} posted; name one with --cycle")


def storm_spec(arguments: argparse.Namespace) -> Path:
    """``--storms``: the spec of fine areas round the next day's storms, written for the mesh door to take as ``--spec``.

    THE BREAKAGE THIS FIXES: the storm finder (:mod:`woof.hex.storm_regions`) was reachable only as a Python module by
    name, from a guidance archive the user had to build; a global mesh round the day's storms took a changelog entry
    to find."""
    import sys
    from . import storm_regions as sr

    if any(getattr(arguments, word, None) is not None for word in ("spec", "roster", "shape", "ellipse")) or (
            getattr(arguments, "point", None) is not None):
        raise MpasPortError("--storms draws the fine areas itself: give it no --point, --shape, --ellipse, --spec or "
                            "--roster")
    folder = Path(getattr(arguments, "out_dir", None) or Path.cwd()).expanduser().absolute() / "storm-regions"
    folder.mkdir(parents=True, exist_ok=True)
    if arguments.storm_guidance is not None:
        with np_load(arguments.storm_guidance) as archive:
            guidance = sr.Guidance.from_mapping({key: archive[key] for key in archive.files})
        where = str(arguments.storm_guidance)
    else:
        if arguments.cycle in (None, "latest"):
            arguments.cycle = latest_gfs_cycle()        # the forecast, with --run, starts from the same cycle
        guidance = sr.gfs_guidance(arguments.cycle, folder / "gfs",
                                   log=lambda line: print(line, file=sys.stderr, flush=True))
        where = f"GFS {arguments.cycle}"
        np_savez(folder / "storm-guidance.npz", **sr.guidance_archive(guidance))
    budget = arguments.storm_cells
    if budget is None:
        from .mesh_point import device_verdict, installed_card, resolve_card

        card = resolve_card(arguments.card) or installed_card()
        if card is None:
            raise MpasPortError("--storms sizes its fine areas to a cell budget: no card is named or can be read here, "
                                "so pass --storm-cells N (the whole globe's cells) or --card NAME")
        budget = int(device_verdict(1, card, budget_mib=None if arguments.vram_gib is None
                                    else 1024.0 * float(arguments.vram_gib))["cells_that_fit"])
    storms = sr.find_storms(guidance)

    def confirm(spec) -> int:
        print("storms: counting the chosen globe's cells with the mesh generator ...", file=sys.stderr, flush=True)
        return sr.generator_cells(spec)

    # Sizing takes minutes and printed nothing, which read as a stopped command.
    print(f"storms: {len(storms)} found; sizing their fine areas to {int(budget):,} cells (some minutes) ...",
          file=sys.stderr, flush=True)
    result = sr.allocate(storms, budget_cells=int(budget), background_km=float(arguments.background_km),
                         spacings_km=(float(arguments.storm_dx_m) / 1000.0,), max_regions=int(arguments.storm_count),
                         count=lambda spec: sr.census_cells(spec), confirm=confirm)
    if result.spec is None:
        raise MpasPortError(
            f"{where}: {len(storms)} storms found in the next {guidance.hours:g} h and none fits {int(budget):,} cells on "
            f"a {arguments.background_km:g} km globe at {arguments.storm_dx_m:g} m; raise --storm-cells or "
            "--background-km, or coarsen --storm-dx-m")
    path = folder / "storm-regions-spec.json"
    path.write_text(json.dumps(result.spec, indent=1) + "\n", encoding="utf-8")
    receipt = dict(schema="hexcore.storm-regions/v1", guidance=where, budget_cells=int(budget), cells=result.cells,
                   candidates=len(storms), storms=[sr.asdict(s) for s in result.storms], spec=str(path))
    (folder / "storm-regions.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(f"storms: {len(result.storms)} fine areas at {arguments.storm_dx_m:g} m from {where} "
          f"({len(storms)} found, {result.cells:,} of {int(budget):,} cells): "
          + "; ".join(f"{s.lat:.1f},{s.lon:.1f} {s.semi_major_km:.0f} x {s.semi_minor_km:.0f} km"
                      for s in result.storms) + f"; spec {path}", flush=True)
    arguments.spec = path
    return path


def np_load(path: Path):
    import numpy as np

    return np.load(path, allow_pickle=False)


def np_savez(path: Path, **arrays) -> None:
    import numpy as np

    np.savez_compressed(path, **arrays)


def run_mesh_plan(arguments: argparse.Namespace) -> int:
    from .swath.sizing import dry_run
    from .global_ensemble import zoom_ensemble_door

    # An ensemble word on a road that runs no ensemble is refused, never accepted and left unread.
    zoom_ensemble_door(arguments)
    if getattr(arguments, "storms", False):
        storm_spec(arguments)
    if arguments.spec is None:
        _say_no_effect(arguments)
    if getattr(arguments, "global_mesh", False) and not getattr(arguments, "plan_only", False):
        return run_global_mesh(arguments)
    if arguments.spec is not None and getattr(arguments, "generate", False) and not getattr(arguments, "plan_only", False):
        # A drawn spec (docs/mesh-studio) or a globe row with --generate is a whole globe to build.
        # THE BREAKAGE THIS PREVENTS (0.7.13): the command the drawing page prints, `mesh-plan --spec custom.json
        # --generate`, printed the cell count, returned success and built nothing.
        document = spec_row(arguments)
        if document is None or (document.get("domain") or {}).get("kind", "globe") != "region":
            arguments.global_mesh = True
            return run_global_mesh(arguments)
    drawn = (getattr(arguments, "shape", None) is not None
             or getattr(arguments, "ellipse", None) is not None)
    if (getattr(arguments, "point", None) is not None or drawn) and arguments.spec is not None:
        raise MpasPortError(
            "--spec and --point (or --shape/--ellipse) were both given; a plan prices one "
            "request. --spec hands the generator an authored spec (or a mesh row) unchanged, "
            "--point and a drawn core write the ladder spec for you"
        )
    row = spec_row(arguments)
    if getattr(arguments, "plan_only", False):
        return run_plan_only(arguments, row)
    if getattr(arguments, "run", False):
        raise MpasPortError("--run requires --global-mesh --generate")
    if row is not None:
        # A mesh row: a region goes down the limited-area road the point door builds (the pair, the
        # geography on a halo, the cut, the runtime rows); a globe is the zoom-globe door's.
        if (row.get("domain") or {}).get("kind", "globe") != "region":
            raise MpasPortError(
                "this mesh row is a whole globe: --generate --out-dir DIR builds it, --global-mesh prices it, and "
                "--plan-only prices it zone by zone.  For a limited-area mesh give the row a domain "
                "{\"kind\": \"region\", \"rim_km\": ...}")
        from .mesh_point import run_point

        return run_point(arguments)
    if getattr(arguments, "point", None) is not None or drawn:
        from .mesh_point import run_point

        return run_point(arguments)
    if arguments.spec is None:
        raise MpasPortError(
            "neither --spec nor --point was given; a plan needs a request. "
            "Pass --spec SPEC.json for an authored resolution spec, or "
            "--point LAT,LON [--fine-dx-m M --radius-km KM --card KEY] for a "
            "fine core at a point"
        )
    spec = _load(arguments.spec)
    words = door_generator_words(arguments)
    named_card = arguments.card
    b200 = named_card is not None and named_card.strip().lower() == "b200"
    receipt = dry_run(
        spec,
        engine=arguments.mesh_exe,
        card=None if b200 else arguments.card,
        vram_gib=None if b200 else arguments.vram_gib,
        **({"generator_words": words} if words else {}),
    )
    if b200:
        from . import card_fit, mesh_point, physics_default

        options = mesh_point.regional_memory_options(arguments)
        receipt["forecast_device_fit"] = card_fit.predict(
            receipt["predicted_cells"], card=mesh_point.resolve_card(named_card),
            levels=options["levels"] or 55, suite=options.get("suite") or physics_default.default_suite(),
            budget_mib=None if arguments.vram_gib is None else 1024.0 * arguments.vram_gib,
            dt_seconds=1, hours=1)
    if arguments.json:
        print(receipt_json(receipt, indent=2, sort_keys=True))
    else:
        print("\n".join(_report(spec, receipt)))
        if b200:
            fit = receipt["forecast_device_fit"]
            print(f"  B200 global forecast memory requires {fit['required_free_mib']:,.1f} MiB free")
    if arguments.out is not None:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(
            receipt_json(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return 0


def door_generator_words(arguments: argparse.Namespace) -> list[str]:
    """The generator's words for ``--geometry`` and ``--ramp-onset`` on a spec the door did not write as a row
    (the generator's own resolution spec, or the registered ladder): nothing for geometry 1."""

    from . import mesh_ask

    try:
        return list(mesh_ask.door_generator(arguments)["words"])
    except mesh_ask.MeshAskRefusal as error:
        raise MpasPortError(str(error)) from error


def spec_row(arguments: argparse.Namespace) -> dict[str, Any] | None:
    """The mesh row ``--spec`` names (:mod:`woof.hex.mesh_ask`), or None for the generator's own spec."""

    path = getattr(arguments, "spec", None)
    if path is None:
        return None
    from . import mesh_ask

    document = _load(path)
    return dict(document) if mesh_ask.is_row(document) else None


def _rate_words(fit: Mapping[str, Any]) -> str:
    """Whose measured run the quoted minutes stand on, and what a first run adds to them.

    THE BREAKAGE THIS PREVENTS (0.7.8 release check, 16 Dec 2026): the printed plan said "a measured run of this route,
    card" where the rate was another suite's; only --json named it, and only --json had the first run's compile time."""

    suite, reference = fit["physics"]["suite"], fit["runtime"].get("reference") or {}
    counted = fit["runtime"].get("measured_cards")
    if fit["runtime"].get("card_ratio"):
        words = f"scaled from a measured run of {suite} on another card by the cards' speed"
    elif reference.get("suite") == suite:
        words = "extrapolated from a measured run of " + suite + (
            " on this card" if counted else " on this card and card count")
    else:
        words = f"{suite} was not timed on this card and card count: the rate is {reference.get('suite')}'s"
    if counted:
        words += f"; no run on {fit['cards']} cards was timed: this is the time on {counted}"
    return words + (f"; {reference['startup_note']}" if reference.get("startup_note") else "")


def run_plan_only(arguments: argparse.Namespace, row: Mapping[str, Any] | None) -> int:
    """``--plan-only``: the price of a mesh, printed before anything is generated.

    Columns in all and in each zone, the spacing percentiles, the admitted time step and the card
    memory by the engine's own estimate (:mod:`woof.hex.card_fit`) for 1, 2, 4 and 8 cards.  Takes a
    mesh row, or the --point ladder's own arguments (which it reads as the row they are).
    """

    from . import mesh_ask, mesh_point

    if getattr(arguments, "generate", False) or getattr(arguments, "run", False):
        raise MpasPortError("--plan-only generates and runs nothing; drop --generate and --run, or drop --plan-only")
    if row is None:
        if getattr(arguments, "spec", None) is not None:
            raise MpasPortError(
                "--plan-only prices a mesh row (zones, not regions); this --spec is the generator's own resolution "
                "spec, which plain mesh-plan --spec prices")
        if not any(getattr(arguments, word, None) is not None for word in ("point", "shape", "ellipse")):
            raise MpasPortError("--plan-only needs --spec ROW.json, or --point (or a drawn core) with --fine-dx-m")
        row = mesh_point.arguments_row(arguments)
    cards = [arguments.card] if getattr(arguments, "card", None) else None
    # THE BREAKAGE THIS PREVENTS (0.7.8 release check, 16 Dec 2026): --physics-suite rrfs_v2_dev with --plan-only priced
    # hrrrv5 and convection_permitting on a globe, and said nothing of the suite that was asked.
    options = mesh_point.regional_memory_options(arguments)
    suite, levels = options.get("suite"), options.get("levels")
    suites = (((suite, levels or dict(mesh_ask.PLAN_SUITES).get(suite, 55)),) if suite else
              tuple((name, levels) for name, _ in mesh_ask.PLAN_SUITES) if levels else None)
    try:
        planned = mesh_ask.plan(row, engine=arguments.mesh_exe, cards=cards, suites=suites,
                                geometry=getattr(arguments, "geometry", None),
                                ramp_onset=getattr(arguments, "ramp_onset", None),
                                regional_memory=options,
                                budget_mib=None if arguments.vram_gib is None else 1024.0 * arguments.vram_gib)
    except mesh_ask.MeshAskRefusal as error:
        raise MpasPortError(str(error)) from error
    solo = [entry["cards"].get("1", {}) for entry in planned["memory"].values() if "cards" in entry]
    if cards and any(one and not one["fits"] for one in solo):
        planned["largest_radius_km"] = largest_planned_radius(arguments, planned, solo)
    if arguments.json:
        print(receipt_json(planned, indent=2, sort_keys=True))
    else:
        print("\n".join(mesh_ask.report(planned)))
    if arguments.out is not None:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(receipt_json(planned, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                                 newline="\n")
    return 0


def largest_planned_radius(arguments: argparse.Namespace, planned: Mapping[str, Any], solo: Sequence[Mapping[str, Any]]
                           ) -> float | None:
    """The largest ``--radius-km`` whose plan fits one card with every suite priced, to about 2 per cent; None for a drawn
    area, a mesh row, or a card that holds hardly any core."""

    from . import mesh_ask, mesh_point

    if getattr(arguments, "point", None) is None or getattr(arguments, "spec", None) is not None or arguments.zone:
        return None
    words = argparse.Namespace(**vars(arguments))
    options = mesh_point.regional_memory_options(arguments)
    suites = tuple((key.split("/", 1)[1], entry["levels"]) for key, entry in planned["memory"].items() if "cards" in entry)

    def fits(radius: float) -> bool:
        words.radius_km = radius
        try:
            tried = mesh_ask.plan(mesh_point.arguments_row(words), engine=words.mesh_exe, cards=[words.card], suites=suites,
                                  geometry=getattr(words, "geometry", None), ramp_onset=getattr(words, "ramp_onset", None),
                                  regional_memory=options,
                                  budget_mib=None if words.vram_gib is None else 1024.0 * words.vram_gib)
        except MpasPortError:
            return False
        return all(entry["cards"]["1"]["fits"] for entry in tried["memory"].values() if "cards" in entry)

    return _largest(fits, float(arguments.radius_km), 5.0 * float(arguments.fine_dx_m) / 1000.0)


def _largest(fits: Any, high: float, least: float) -> float | None:
    """The largest whole number under ``high`` that ``fits``, to about 2 per cent; None under ``least``."""
    low = 0.0
    for _ in range(8):
        middle = float(round(0.5 * (low + high)))
        if low < middle < high:
            low, high = (middle, high) if fits(middle) else (low, middle)
        if high - low <= max(1.0, 0.02 * high):
            break
    return low if low >= least else None


def add_mesh_plan_parser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "mesh-plan",
        help="size a mesh before it is built, build it, and with --global-mesh run a forecast on it "
             "(`woof hex zoom` is that forecast in one short command)",
    )
    _mesh_plan_options(parser)
    parser.set_defaults(handler=run_mesh_plan)


#: What `woof hex zoom` runs when the options are left out: a 3 km core of 200 km radius on a 96 km globe, one day.
ZOOM_DEFAULTS = {"fine_dx_m": 3000.0, "background_km": 96.0, "hours": 24.0, "cycle": "latest"}
ZOOM_RADIUS_KM = 200.0
#: mesh-plan's options that `zoom` does not take: what it does itself, and a limited-area cut's.
ZOOM_NOT_TAKEN = ("global_mesh", "generate", "run", "template_only", "parent_static", "halo_km", "cull_pad_scale")


def add_zoom_parser(commands: argparse._SubParsersAction) -> None:
    """``woof hex zoom``: ``mesh-plan --global-mesh --generate --run`` with its everyday words and defaults.

    THE BREAKAGE THIS PREVENTS (0.7.13): the zoom globe had no command of its own; it ran through ``mesh-plan``, whose
    help said "price a resolution spec", with four extra switches."""
    parser = commands.add_parser(
        "zoom",
        help="one command: a forecast on a globe with one fine area (mesh, start, forecast, maps)",
        description="Run a forecast on a globe with one fine area around a point: mesh, start, forecast, maps.")
    _mesh_plan_options(parser)
    parser.add_argument("--work-dir", dest="out_dir", type=Path, default=None, metavar="DIR",
                        help="a new folder for everything the run writes (the same as --out-dir)")
    parser.add_argument("--stage", choices=("plan", "all"), default="all",
                        help="plan: print the size, memory and time of the run, and start nothing")
    words = {
        "point": "the centre of the fine area, LAT,LON",
        "source": "the analysis to start from (default: the finest one that covers the fine area, else GFS; "
                  "`woof hex sources` lists them)",
        "fine_dx_m": "the cell size of the fine area, in metres (default 3000)",
        "radius_km": f"how far the fine area reaches from the point (default {ZOOM_RADIUS_KM:g}, or less where the card "
                     "does not hold that)",
        "background_km": "the cell size of the rest of the globe (default 96)",
        "hours": "how long to forecast (default 24)",
        "history_every_minutes": "minutes between saved states, and so between maps (default 60, or the longest step under "
                                 "it that divides the run)",
        "cycle": "the start time in UTC, YYYY-MM-DDTHH, or latest, the source's newest posted cycle (default latest)",
        "plan_only": "the same as --stage plan",
    }
    kept = {}
    for action in list(parser._actions):
        if action.dest in words:
            action.help = words[action.dest]
        if action.dest in ZOOM_NOT_TAKEN:
            # The command's own work (it builds and runs the globe), or a region's: not an option of zoom at all, so a
            # word given to it is refused, not taken and left unread.
            kept[action.dest] = action.default
            parser._remove_action(action)
            for group in parser._action_groups:
                if action in group._group_actions:
                    group._group_actions.remove(action)
            for word in action.option_strings:
                parser._option_string_actions.pop(word, None)
    parser.set_defaults(handler=run_zoom, radius_km=None, **kept, **ZOOM_DEFAULTS)


def _say_no_effect(arguments: argparse.Namespace) -> None:
    import sys
    from .mesh_point import no_effect_lines

    for line in no_effect_lines(arguments):
        print(f"woof hex {getattr(arguments, 'command', None) or 'mesh-plan'}: {line}", file=sys.stderr, flush=True)


def run_zoom(arguments: argparse.Namespace) -> int:
    """One zoom globe, from the point to its maps (:func:`run_global_mesh`)."""

    if getattr(arguments, "storms", False):
        storm_spec(arguments)
    if not any(getattr(arguments, word, None) is not None for word in ("point", "shape", "ellipse", "spec", "roster")):
        raise MpasPortError("name the centre of the fine area: woof hex zoom --point LAT,LON --work-dir DIR "
                            "(or draw it: --shape FILE, or let the day's storms place it: --storms)")
    plan_only = arguments.stage == "plan" or bool(arguments.plan_only)
    arguments.global_mesh, arguments.plan_only = True, False
    arguments.generate = arguments.run = not plan_only
    if arguments.run and arguments.out_dir is None:
        raise MpasPortError("--work-dir DIR is required: a new folder for everything the run writes "
                            "(--stage plan prints the size and the time, and needs none)")
    if arguments.spec is None:
        _say_no_effect(arguments)
    # No radius named: 200 km, or the largest the card holds (run_global_mesh, which says so).
    arguments.shrink_radius = arguments.radius_km is None
    if arguments.shrink_radius:
        arguments.radius_km = ZOOM_RADIUS_KM
    return run_global_mesh(arguments)


def _mesh_plan_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--spec", type=Path, default=None,
        help="the resolution spec JSON rw_mpas_mesh would be given, or a mesh ROW "
             "(gpuwm-hex.mesh-ask/v1: background, zones, grading, globe or region; "
             "docs/mesh-rows.md), or --point, below",
    )
    parser.add_argument(
        "--plan-only", action="store_true",
        help="price a mesh row (or the --point ladder) and stop: columns in all and in each zone, "
             "spacing percentiles, the admitted time step, card memory for 1, 2, 4 and 8 cards",
    )
    parser.add_argument(
        "--card", default=None,
        help="the card to size the run for: a memory size (24gb) or a card's name (rtx-3090). Default: the card in this "
             "computer",
    )
    parser.add_argument(
        "--vram-gib", type=float, default=None,
        help="a device budget instead of the named card's own memory",
    )
    parser.add_argument("--mesh-exe", type=Path, default=None)
    parser.add_argument(
        "--out", type=Path, default=None, help="write the receipt here as well"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="print the whole receipt instead of the report",
    )
    from .mesh_point import add_point_arguments

    add_point_arguments(parser)
    storms = parser.add_argument_group("fine areas round the next day's storms (instead of --point or --spec)")
    storms.add_argument(
        "--storms", action="store_true",
        help="find the storms of the next 24 h in the GFS run of --cycle (rain, 10 m wind and gusts, sea-level "
             "pressure, 850 hPa vorticity and CAPE), rank them toward land and give each a storm-shaped fine area, as "
             "many as --storm-cells holds; the globe is then priced, built or run as with --spec")
    storms.add_argument("--storm-dx-m", type=float, default=3000.0, metavar="M",
                        help="the cell size of the storms' fine areas, in metres (default 3000)")
    storms.add_argument("--storm-cells", type=int, default=None, metavar="N",
                        help="the whole globe's cells (default: what the card holds, the card named by --card or the "
                             "one in this computer)")
    storms.add_argument("--storm-count", type=int, default=8, metavar="N",
                        help="the most storms given a fine area (default 8)")
    storms.add_argument("--storm-guidance", type=Path, default=None, metavar="FILE",
                        help="read the storms from this archive (.npz: lats, lons, land_mask and the 24 h keys of "
                             "woof.hex.storm_regions) instead of GFS; --storms writes the one it reads to "
                             "storm-regions/storm-guidance.npz")
    from woof.output_formats import add_arguments
    add_arguments(parser)
    from .wave_options import add_arguments as add_wave_arguments
    add_wave_arguments(parser)
    global_group = parser.add_argument_group("generated global variable-resolution forecast")
    from .products_door import add_label_arguments

    add_label_arguments(global_group)
    global_group.add_argument("--global-mesh", action="store_true",
                              help="price/build the whole global mesh, without a limited-area cull")
    global_group.add_argument("--template-only", action="store_true",
                              help="with --global-mesh --generate: build (or fetch) only the point's cap-family "
                                   "rotation template, staged into WOOF_HEX_PREP_STORE_OUTBOX for an image bake; "
                                   "no static, no run")
    global_group.add_argument("--run", action="store_true",
                              help="with --global-mesh --generate: init-source, forecast and Rust products")
    global_group.add_argument("--cards", type=int, default=None, metavar="N",
                              help="same-host cards the forecast runs on, one rank per card (default: the "
                                   "--samehost-devices count, else 1); the plan prices the largest "
                                   "rank (on the MPAS route from the rank ledger the forecast door admits it "
                                   "with) and lists every count up to 8; with --run it passes --samehost-devices "
                                   "0..N-1 when --samehost-devices names none")
    global_group.add_argument("--source", default=None, help="an init-source table row")
    global_group.add_argument("--cycle", default=None,
                              help="YYYY-MM-DDTHH, or latest: the source's newest posted cycle")
    from .global_cycle import add_cycle_arguments
    add_cycle_arguments(global_group)
    global_group.add_argument("--boundary-cycle", default=None, metavar="YYYY-MM-DDTHH",
                              help="for a named blend: outside source cycle, possibly earlier than the start")
    global_group.add_argument("--lead-hours", type=int, default=0, metavar="H",
                              help="with --run: start from this forecast hour of --cycle (a forecast source's own "
                                   "cadence, e.g. GFS 2026-10-23T18 --lead-hours 348); the run's start is cycle + H")
    global_group.add_argument("--from-last-hour", action="store_true",
                              help="with --run: start from the source's LAST forecast hour for --cycle and run --hours "
                                   "on (a free run of our own model past the source; the receipt says so)")
    global_group.add_argument("--hours", type=float, default=12.0)
    global_group.add_argument("--history-every-minutes", type=int, default=None, metavar="M",
                              help="minutes between saved frames; must divide --hours into whole steps. Default: 60, "
                                   "or the longest divisor of it that divides the run. The plan prints the disk "
                                   "it takes")
    global_group.add_argument("--staged", type=Path, action="append", default=[])
    global_group.add_argument("--source-table", type=Path, default=None)
    global_group.add_argument("--member", type=int, default=None,
                              help="the member of an ensemble --source (gefs 0..30); for a named blend, the inside "
                                   "row's member (refs-gfs, refs-gefs: REFS 1..5)")
    global_group.add_argument("--outside-member", type=int, default=None, metavar="N",
                              help="for a named blend whose outside row is an ensemble (hrrr-gefs, refs-gefs): that "
                                   "row's member (GEFS 0..30); experimental")
    global_group.add_argument("--start-condensate", choices=("auto", "source", "companion"), default=None,
                              help="for a named blend over REFS: auto (default) gives the member, whose files carry "
                                   "none, the deterministic RRFS's cloud and precipitation; source leaves it dry, as "
                                   "published; companion is auto, refused when they cannot be used")
    global_group.add_argument("--source-cache", type=Path, default=None, metavar="DIR",
                              help="for a named blend over REFS: a companion fetch cache shared between members of "
                                   "one cycle and lead")
    global_group.add_argument("--earth2-input", type=Path, default=None, metavar="DIR",
                              help="for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast "
                                   "folder (`woof fetch --source earth2-<model>`) every start reads in place, with no "
                                   "inference: a member's start reads that member's frames (--members k -> member k)")
    global_group.add_argument("--jobs", type=int, default=8)
    global_group.add_argument("--region", action="append", default=[],
                              help="products view NAME=region:CLAT,CLON,W_KM,H_KM")
    from .forecast_flags import add_forecast_arg
    add_forecast_arg(global_group, parser)
    global_group.add_argument("--physics-suite", default=None, metavar="SUITE",
                              help="the physics suite the forecast will run (hrrrv5, convection_permitting, ...): the "
                                   "plan prices its card memory and time on it, and --run forecasts with it. The "
                                   "older --forecast-arg=--physics-suite=SUITE. Default: the hex default physics")
    ensemble_group = parser.add_argument_group(
        "zoom-globe ensemble (experimental, opt-in)",
        "with --global-mesh --generate --run: one mesh and static, a start per member (--members, crossed with "
        "--lagged), the members' forecasts over --cards card queues, each member's maps on every view and the "
        "ensemble's maps (mean, spread, probabilities) per view; RUN/ensemble.json lists every member and the missing "
        "ones with their stage and reason. Without --members the door runs one member, as before")
    from .global_ensemble import add_ensemble_arguments
    add_ensemble_arguments(ensemble_group)
    ensemble_group.add_argument("--member-physics", default=None, metavar="SUITE[,SUITE...]",
                                help="with --members: the members' physics suites, dealt in turn "
                                     "(hrrrv5,convection_permitting: every other member); MEMBER=SUITE gives one "
                                     "member its own. Members of one suite share a card; the mesh is shared by all")
    ensemble_group.add_argument(
        "--prepare-only", action="store_true", default=False,
        help="EXPERIMENTAL, with --roster or --members: plan, mesh, static and every member's start (a roster's "
             "perturbed starts with their checks) on this host's cores, then stop before any card is asked; "
             "RUN/ensemble.json records each start")
    ensemble_group.add_argument(
        "--roster", type=Path, default=None, metavar="ROSTER.json",
        help="EXPERIMENTAL, off by default: a gpuwm.roster.v1 member roster; its rows whose engine is hex run as the "
             "members of one zoom-globe ensemble (each row's start, outside run, perturbation, stochastic physics and "
             "hours; the roster names the place, core, suite and cycle). With --global-mesh --generate --run --card "
             "--out-dir; each member's hours go to RUN/members/<id>/pool (gpuwm.member-pool.v1) and "
             "RUN/members/<id>/columns while it runs, its record to RUN/members/<id>/roster-member.json. A roster whose "
             "hex.mesh is \"region\" is `woof hex regional --roster`")
    ensemble_group.add_argument(
        "--lattice", type=Path, default=None, metavar="EXPERIMENT.toml",
        help="with --roster: the experiment `woof domain` wrote for the roster's regional members, whose grid every "
             "pooled hour is put on (default: the roster's own regional.domain)")
    ensemble_group.add_argument(
        "--no-products", action="store_true", default=False,
        help="with --roster: draw no map of a member's own and no ensemble map here; the pooled ensemble is drawn from "
             "the members' pools (woof ensemble-products --members)")


__all__ = ["add_mesh_plan_parser", "add_zoom_parser", "run_mesh_plan", "run_zoom"]


#: THE BREAKAGE THIS PREVENTS (U-H6, a recorded run, 2026-10-26; zoom
#: globes use premade circular VR meshes rotated to the user's point, never fresh mesh generation on the start
#: path): a zoom globe (120 -> 15 km, 2,000 km core at 40N 97W) on a new box generated its mesh with rw_mpas_mesh
#: (16.6 s) because the library holds exact points only. A concentric cap family is the same mesh wherever its
#: centre is, so the door rotates the family's template (centred at the moving door's TEMPLATE_CENTER and keyed in
#: the prep store by its spec alone, so the bake's library runs stage it) to the point, as storm-following start
#: members already do. An exact-point library entry still wins; any other spec (several centres, a non-cap shape,
#: a uniform globe) and a point near the template's antipode generate as before.
ROTATION_TEMPLATE_NAME = "zoom-globe rotation template"


def concentric_cap_center(spec: Mapping[str, Any]) -> tuple[float, float] | None:
    """The one centre every refinement region of SPEC is a cap about, else None (rotation would not preserve it)."""
    regions = spec.get("regions") or []
    centres = set()
    for region in regions:
        shape = region.get("shape") or {}
        if shape.get("kind") != "cap" or set(shape) - {"kind", "center_deg", "radius_km"}:
            return None
        lat, lon = (float(value) for value in shape["center_deg"])
        centres.add((lat, lon))
    return next(iter(centres)) if len(centres) == 1 else None


def rotation_template_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """SPEC's cap family about the template centre, named for the family alone (no point): the prep-store key."""
    from .moving_members import TEMPLATE_CENTER

    template = json.loads(json.dumps(spec))
    template["name"] = ROTATION_TEMPLATE_NAME
    for region in template["regions"]:
        region["shape"]["center_deg"] = [float(TEMPLATE_CENTER[0]), float(TEMPLATE_CENTER[1])]
    return template


def samehost_cards(flags: list[str]) -> int | None:
    """The number of devices named in the forecast flags (the last occurrence wins), or None."""
    count = None
    for index, item in enumerate(flags):
        name, equals, value = str(item).partition("=")
        if name in ("--devices", "--samehost-devices"):
            if not equals:
                value = str(flags[index + 1]) if index + 1 < len(flags) else ""
            count = len([device for device in value.split(",") if device.strip()])
    return count


def plan_cards(arguments: argparse.Namespace, flags: list[str]) -> int:
    """The cards a globe plan prices and runs on: ``--cards``, else the forecast's ``--samehost-devices``, else 1."""
    asked = getattr(arguments, "cards", None)
    named = samehost_cards(flags)
    if asked is not None and int(asked) < 1:
        raise MpasPortError(f"--cards is one or more cards, got {asked}")
    if asked is not None and named is not None and int(asked) != named:
        raise MpasPortError(f"--cards {asked} and --samehost-devices ({named} cards) disagree; "
                            "the plan prices the cards the forecast runs on, so give one")
    return int(asked if asked is not None else named or 1)


def _producer_suite(forecast_flags: Sequence[str]) -> str | None:
    """The suite the init names when it initializes through its own producer (hrrrv5, rrfs_*), else None."""
    from .physics_default import init_flags, init_producer
    flags = init_flags(forecast_flags)
    if "--physics-suite" not in flags:
        return None
    suite = flags[flags.index("--physics-suite") + 1]
    return suite if init_producer(suite) else None


def producer_init_geog(forecast_flags: Sequence[str], geog: Any) -> list[str]:
    """``--geog`` for init-source when the planned suite builds its own static (init_sources.producer_geog_flags).

    THE BREAKAGE THIS PREVENTS (zoom globe + hrrrv5 from IFS, 2026-10-31): the door's init-source passed no
    geography, so the RRFS producer refused at the init ("mesh.static.nc lacks landusef, soilf, lai12m ... Pass
    --grid and --geog"). Every other suite's init argv is unchanged.
    """
    return ["--geog", str(geog)] if _producer_suite(forecast_flags) is not None and geog is not None else []


def _producer_makes_drag_file(forecast_flags: Sequence[str], geog: Any) -> bool:
    """Whether the suite's init producer writes ugwp_oro_data.nc itself (its GSL generator, which needs GSL's
    topo_ugwp_30s and topo_ugwp_2.5m in the geography; cold_start_rrfs._gsl_orography)."""
    suite = _producer_suite(forecast_flags)
    if suite is None or geog is None:
        return False
    from .mpasphys.rrfs.cold_start_rrfs import producer_for_suite
    found = producer_for_suite(suite)
    if found is None:
        return False
    gwd = found[1].get("gwd") or {}
    return gwd.get("default") == "gsl-oro" and all((Path(geog) / name).exists() for name in gwd.get("geog", ()))


def orographic_statistics_job(forecast_flags: Sequence[str], mesh: str, grid: Path, geog: Any, root: Path):
    """Start hex's own drag statistics (woof.hex.ugwp_oro, Rust on every core) beside the init, or None.

    THE BREAKAGE THIS PREVENTS (zoom globe + hrrrv5, 2026-10-31): the zoom-globe door had no drag-statistics step,
    which the global, country and regional doors have; hrrrv5's GSL drag (bl_ugwp_gwdo) reads the twenty per-cell
    statistics, so the forecast door built them on the card's clock. None when the run's physics reads none, when
    the caller names its own --orographic-statistics, or when the producer's GSL generator makes the file (it wins,
    as on the regional door).
    """
    from .ugwp_oro import forecast_args_read_ugwp
    flags = [str(item) for item in forecast_flags]
    if (not forecast_args_read_ugwp(flags)
            or any(item.split("=", 1)[0] == "--orographic-statistics" for item in flags)
            or _producer_makes_drag_file(flags, geog)):
        return None
    from concurrent.futures import ThreadPoolExecutor
    from .ugwp_oro import prepare_for_forecast
    log = root / "logs" / "orographic-statistics.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    def note(message: Any) -> None:
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"{message}\n")

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ugwp-oro")
    future = pool.submit(prepare_for_forecast, ["--mesh", mesh, *flags], grid, geog, log=note)
    pool.shutdown(wait=False)
    return future


def kim_statistics_job(suites: Sequence[Sequence[str]], grid: Path, geog: Any, cycle: str, root: Path):
    """Start what a gfs_v17 member reads beside its start, or None: the drag's MPAS PR #1408 statistics of this mesh
    (woof.hex.kim_gwd_static) and the cycle's radiation, photochemistry and aerosol tables. ``suites``: the forecast words
    of each physics the run has.

    THE BREAKAGE THIS PREVENTS (0.7.13 and earlier): the zoom-globe door did neither, where the global door does both, so
    a gfs_v17 zoom globe built and downloaded them while it held the card, and one ordered with --geog stopped there on "no
    geography root", because the forecast is not told the folder its static came from."""
    from .kim_gwd_static import forecast_args_select_kim, prepare_for_forecast
    kim = next((words for words in ([str(w) for w in one] for one in suites) if forecast_args_select_kim(words)), None)
    v17 = any(str(w) == "gfs_v17" or str(w).endswith("=gfs_v17") for one in suites for w in one)
    if kim is None and not v17:
        return None
    from concurrent.futures import ThreadPoolExecutor
    log = root / "logs" / "gfs-v17-inputs.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    def note(message: Any) -> None:
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"{message}\n")

    def make() -> None:
        if kim is not None:
            prepare_for_forecast(kim, grid, geog, log=note)
        if v17:
            from .gfs_v17_start import stage_gfs_v17_fix_files
            stage_gfs_v17_fix_files(str(cycle), log=note)

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gfs-v17-inputs")
    future = pool.submit(make)
    pool.shutdown(wait=False)
    return future


def finish_orographic_statistics(job, forecast_flags: Sequence[str], root: Path) -> dict[str, Any] | None:
    """The drag statistics file the forecast reads: the producer's (init/ugwp_oro_data.nc), else hex's own."""
    from .ugwp_oro import UgwpOroError, forecast_args_read_ugwp
    if job is not None:
        try:
            record = job.result()
        except UgwpOroError as error:
            raise MpasPortError(f"the GSL drag's orographic statistics could not be built: {error}") from None
        return None if record is None else {"path": str(record["out"]), "method": "hex-ugwp-oro",
                                            **{k: record[k] for k in ("sha256", "source", "seconds") if k in record}}
    flags = [str(item) for item in forecast_flags]
    made = root / "init" / "ugwp_oro_data.nc"
    if (forecast_args_read_ugwp(flags) and made.is_file()
            and not any(item.split("=", 1)[0] == "--orographic-statistics" for item in flags)):
        return {"path": str(made), "method": "gsl-oro"}
    return None


def flag_value(flags: Sequence[str], name: str) -> str | None:
    """The last value ``flags`` give ``name`` (``NAME VALUE`` or ``NAME=VALUE``), else None."""
    value = None
    items = [str(item) for item in flags]
    for index, item in enumerate(items):
        if item == name and index + 1 < len(items):
            value = items[index + 1]
        elif item.startswith(name + "="):
            value = item.split("=", 1)[1]
    return value


def fullstep_lts_mode(flags: Sequence[str]) -> str | None:
    """The full-step LTS mode the forecast arguments ask (``active`` unless ``--fullstep-lts-mode`` names another),
    or None when they leave it off (the last of ``--fullstep-local-timestep`` / ``--no-fullstep-local-timestep``)."""
    switch = [str(item) for item in flags
              if str(item) in ("--fullstep-local-timestep", "--no-fullstep-local-timestep")]
    if not switch or switch[-1] != "--fullstep-local-timestep":
        return None
    return flag_value(flags, "--fullstep-lts-mode") or "active"


def suite_forecast_args(arguments: argparse.Namespace) -> list[str]:
    """``--forecast-arg`` with ``--physics-suite SUITE`` folded in, so the plan prices and --run forecasts that suite.

    THE BREAKAGE THIS PREVENTS (render-anywhere items 5 and 12, hex 0.6.2, 22 Nov 2026, four places): the plan had
    no suite word, so `mesh-plan --global-mesh --card rtx-5090` priced the default suite (15.3 GB, "fits" a 16 GB
    card) for runs that then forecast hrrrv5, whose admission asked 24.5-27.0 GB after the mesh, static and init were
    paid for. Named, the plan prices hrrrv5 (29.7 GB required on the Singapore-Sabah mesh)."""
    named = [str(item) for item in getattr(arguments, "forecast_arg", None) or ()]
    suite = getattr(arguments, "physics_suite", None)
    if not suite:
        return named
    word = f"--physics-suite={suite}"
    if any(item.split("=", 1)[0] == "--physics-suite" for item in named) and word not in named:
        raise MpasPortError(f"--physics-suite {suite} and a different --forecast-arg=--physics-suite were both "
                            "given; name the suite once")
    return named if word in named else [*named, word]


def _zoom_cadence(hours: float, dt: float) -> int:
    """Minutes between frames of a globe whose caller named none: hourly, fitted to the run (global_door)."""
    from .global_door import history_cadence

    return int(history_cadence(hours, None, 60, {float(dt)}, "this globe")["minutes"])


def _run_zoom_ensemble(zoom: Any, arguments: argparse.Namespace, *, extra: list[str], root: Path, grid: Path,
                       static: Path, geog: Any, row: Any, levels: int, cycle: Any, issued_label: str, spec_sha: str,
                       dt: float, finest: float, courant_limit: Any, measured_fit: Mapping[str, Any], prefix: list[Any],
                       receipt: dict[str, Any], plans: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """A zoom-globe ensemble's forecasts and maps (experimental, --members): the one-member door's forecast command,
    its physics and step, its drag statistics built once, run for every member through the ensemble's group queue
    (:meth:`woof.hex.global_ensemble.ZoomEnsemble.run`).  ``plans``: the words, levels and environment of each suite
    when the members have physics of their own; each suite then has its own forecast command."""
    from woof.output_formats import argument_values
    from .correct_mode import DEFAULT_PHYSICS_MODE
    from .global_door import forecast_arg_physics
    from .mpasphys.route_table import forecast_arg_overrides, named_variant
    from .physics_default import door_step
    from .wave_options import argument_values as wave_arguments

    def one_physics(extra: Sequence[str], levels: int, shared: Mapping[str, Any], ready: Any) -> tuple[dict, dict, Any]:
        """The forecast plan of the members of one suite, its physics as the receipt names it, its drag statistics."""
        extra = list(extra)
        # hex's own GSL drag statistics once, beside the members' inits (orographic_statistics_job), or the first
        # start's producer file (global_ensemble.ZoomEnsemble._prepare_once): every member reads the same file.
        oro_job = orographic_statistics_job(extra, row.name, grid, geog, root)
        named = forecast_arg_physics(extra)
        physics = {"suite": named.get("suite") or "arwen", "mode": named.get("mode") or DEFAULT_PHYSICS_MODE,
                   **({"profile": named["profile"]} if named.get("profile") else {}),
                   **({"namelist": named["namelist"]} if named.get("namelist") else {})}
        variant = named_variant(named.get("suite"), forecast_arg_overrides(extra))
        if variant is not None:
            physics["variant"] = variant[0]
            physics["differences_from_suite"] = list(variant[1].get("differences_from_suite", ()))
        lts = any(str(item).split("=", 1)[0] == "--fullstep-local-timestep" for item in extra)
        step = [] if lts else door_step(named, dt, finest, courant_limit)
        ready.wait()
        first = shared.get("from_start")
        oro = finish_orographic_statistics(oro_job, extra,
                                           Path(zoom.inputs[first]["init_dir"]).parent if first else root)
        if oro is not None:
            extra += ["--orographic-statistics", oro["path"]]
        extra += argument_values(arguments)
        extra += wave_arguments(arguments)
        forecast = ["forecast", "--mesh", row.name, "--grid", grid, "--static", static, "--init", root / "init.nc",
                    "--init-source", f"{arguments.source} {issued_label}; spec {spec_sha}",
                    "--start-time", cycle.start_time, "--hours", arguments.hours, *step,
                    "--history-every-minutes", arguments.history_every_minutes,
                    "--out", root / "ensemble", "--scratch", root / "scratch", "--no-products", *extra]
        value = {"paths": {"work": str(root), "grid": str(grid)},
                 "commands": {"forecast": [str(item) for item in forecast]},
                 "mesh": {"cells": int(row.n_cells), "id": row.name, "runtime_name": row.name, "kind": "vr-globe",
                          "solo_required_mib": measured_fit.get("required_free_mib")},
                 "vertical": {"n_vert_levels": int(levels)}, "source": arguments.source, "cycle": arguments.cycle,
                 "row": {"id": row.name},
                 "look_args": [word for region in arguments.region for word in ("--region", region)]}
        return value, physics, oro

    if plans:
        value, receipt["physics"] = None, {"members": {}}
        for suite, one in plans.items():
            item = next(zoom.inputs[m.get("input") or m["base_input"]] for m in zoom.members
                        if m.get("physics_suite") == suite and not m.get("refused"))
            _, shared, ready = zoom._sharing(item)
            own, receipt["physics"]["members"][suite], oro = one_physics(one["words"], one["levels"], shared, ready)
            zoom.plans[suite] = (own, dict(one.get("env") or {}))
            value = value or own
            if oro is not None:
                receipt.setdefault("orographic_statistics", oro)
    else:
        value, receipt["physics"], oro = one_physics(extra, levels, zoom.shared, zoom.shared_ready)
        if oro is not None:
            receipt["orographic_statistics"] = oro
    zoom.info.update(start_time=cycle.start_time, physics=receipt["physics"],
                     mesh={"row": row.name, "cells": int(row.n_cells), "grid": str(grid), "static": str(static),
                           "kind": "vr-globe"})
    return zoom.run(value)
def core_centre(spec: Mapping[str, Any]) -> tuple[float, float] | None:
    """The centre of the spec's finest area, or None for a globe with none."""
    regions = spec.get("regions") or []
    if not regions:
        return None
    from .mesh_ask import shape_centre

    shape = min(regions, key=lambda region: float(region["spacing_km"])).get("shape") or {}
    try:
        return tuple(shape_centre(shape))
    except Exception:  # noqa: BLE001 - a shape with no centre is described without a place
        return None


def _minutes(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def own_cards(cells: int, card: Mapping[str, Any], pricing: Mapping[str, Any], flags: Sequence[str]) -> list[int]:
    """This computer's cards a globe runs on when nobody names them, by number: one, and more where one does not hold it
    or the mesh is large enough for a split to pay (:func:`woof.hex.card_choice.choose`)."""

    from . import card_choice, card_fit
    from .rank_processes import supported

    memory = card_choice.visible_memory()
    free = card_choice.free_cards(memory) if memory else []
    if len(free) < 2 or card_choice.one_card_word(flags) is not None:
        return [int(card["ordinal"])]
    ok, why = supported()
    holds = lambda count: card_fit.predict(  # noqa: E731 - the smallest of the cards taken has to hold its share
        cells, cards=count, **{**pricing, "budget_mib": memory[free[count - 1]][0] / card_choice.MIB})["fits"]
    choice = card_choice.choose(cells, len(free), levels=int(pricing["levels"]), fits=holds, several=(ok, "" if ok else why))
    return sorted(free[:int(choice["selected_cards"])]) if choice["selected_cards"] > 1 else [int(card["ordinal"])]


def globe_plan_lines(spec: Mapping[str, Any], fit: Mapping[str, Any], *, card: Mapping[str, Any], finest_m: float,
                     step: Mapping[str, Any], step_seconds: float, source: str | None, named_source: bool) -> list[str]:
    """The plan of a globe in a forecaster's words: size, physics, step, memory, time.  Every figure's basis, the
    generator's words and the state the memory is priced in are in the receipt (``--json``, ``--out``).

    THE BREAKAGE THIS PREVENTS (0.7.13): the plan a user reads before a run said "arwen route", "--geometry 2 --rings
    keep" and "GPUWM_FWD_SPEED=1 (it sets WOOF_GFS_V17_FP32_POOL=1)"."""
    from . import places

    background, regions = float(spec["background_km"]), spec.get("regions") or []
    centre = core_centre(spec)
    cards, hours = int(fit["cards"]), float(fit["hours"])
    fine = finest_m / 1000.0
    if regions and fine < background:
        shape = min(regions, key=lambda region: float(region["spacing_km"])).get("shape") or {}
        reach = f" within {float(shape['radius_km']):g} km of" if shape.get("kind") == "cap" else " around"
        where = f"{reach} {places.coordinates(*centre)} ({places.name_of(*centre)})" if centre else ""
        size = f"{fine:g} km cells{where}, growing to {background:g} km"
    else:
        size = f"{background:g} km cells everywhere"
    suite, profile = fit["physics"]["suite"], fit["physics"].get("profile")
    lines = [f"Globe: {size}",
             f"  size        {fit['cells']:,} cells, {fit['levels']} levels",
             f"  physics     {suite}{' with ' + profile if profile else ''}"
             + ("" if named_source else f", as a run from {source} takes (--source names another start)"),
             f"  time step   {step_seconds:g} s, {int(round(hours * 3600 / step_seconds)):,} steps for {hours:g} h"]
    lts = fit.get("fullstep_lts")
    if lts:
        lines.append("              cells take their own steps; with one step for the whole globe it needs "
                     f"{lts['fixed_step_price']['required_free_mib']:,.0f} MiB")
    here = str(card.get("requested") or "")
    size = re.fullmatch(r"(\d+)gi?b", here)
    name = f"a {size.group(1)} GB card" if size else here or "the card"
    each = "" if cards == 1 else f" on each of {cards} cards"
    lines.append(f"  memory      needs {fit['required_free_mib']:,.0f} MiB free{each}; {name} has "
                 f"{fit['budget_mib']:,.0f} MiB: {'fits' if fit['fits'] else 'does NOT fit'}")
    if not fit["fits"] or cards > 1:
        lines.append(f"              fewest cards that fit: {fit.get('fewest_cards_that_fit') or 'more than 8'}")
    seconds = fit["runtime"].get("seconds")
    if seconds is None:
        lines.append("  time        not known: this physics was never timed on such a card")
    else:
        begin = fit["runtime"].get("startup_seconds")
        lines.append(f"  time        about {_minutes(seconds)} for the forecast"
                     + (f", {_minutes(begin)} of it starting up" if begin else "") + f" ({_rate_words(fit)})")
    host = (fit.get("host_memory") or {}).get("figure_mib")
    if host:
        lines.append(f"  computer    about {host / 1024:,.0f} GB of the computer's own memory")
    return lines


def largest_core_km(arguments: argparse.Namespace, fits: Any) -> float | None:
    """The largest circle, to about 2 per cent, whose globe ``fits`` (a test of a cell count); None for a drawn area, an
    authored spec, or a globe over the card with hardly any core."""

    from . import mesh_point
    from .swath.sizing import dry_run

    if (getattr(arguments, "point", None) is None or getattr(arguments, "spec", None) is not None
            or getattr(arguments, "zone", None)):
        return None
    words = argparse.Namespace(**vars(arguments))

    def cells(radius: float) -> float | None:
        words.radius_km = radius
        try:
            asked = mesh_point.expand_arguments(words, globe=True)
            generator = list((asked.get("generator") or {}).get("words", ()))
            return float(dry_run(asked["spec"], engine=arguments.mesh_exe,
                                 **({"generator_words": generator} if generator else {}))["predicted_cells"])
        except MpasPortError:
            return None

    def holds(radius: float) -> bool:
        count = cells(radius)
        return count is not None and fits(count)

    return _largest(holds, float(arguments.radius_km), 5.0 * float(arguments.fine_dx_m) / 1000.0)


def automatic_source(arguments: argparse.Namespace, spec: Mapping[str, Any], table: Mapping[str, Any]) -> dict[str, Any]:
    """The start a zoom globe gets when ``--run`` names no ``--source``: :func:`woof.hex.blend_start.auto_source` over
    the spec's refined core (its finest region's cap and transition), with the cycle each blend half needs admitted.

    THE BREAKAGE THIS CLOSES: the 0.7.6 changelog says the zoom globe's automatic start takes the blend for a core the
    fitted box holds, but no door called auto_source: ``mesh-plan --run`` without ``--source`` answered "--run
    requires --source and --cycle".  A named ``--source`` still wins; nothing a run named before changes."""

    from .blend_start import auto_source, core_cap

    centre, reach = core_cap(spec)
    latest = str(arguments.cycle).lower() == "latest"      # the newest cycle of the source chosen here
    with contextlib.redirect_stderr(io.StringIO()):        # the box of every source passed over; `why` has the outcome
        source, why = auto_source(table, centre, reach, int(getattr(arguments, "lead_hours", 0) or 0),
                                  cycle=None if latest else arguments.cycle,
                                  boundary_cycle=getattr(arguments, "boundary_cycle", None))
    if source is None:
        raise MpasPortError(f"no --source is named and the init-source table offers no automatic start ({why})")
    from .init_sources import resolve_source

    row = resolve_source(dict(table), source)
    return {"source": source, "why": why, "blend": bool(row.get("blend")),
            "core": None if centre is None else {"centre_deg": [float(v) for v in centre], "reach_km": float(reach)}}


def run_global_mesh(arguments: argparse.Namespace) -> int:
    """A generated spec to a bound global forecast through existing doors.

    No per-event registry edits, source adapters, boundary inventing or
    replacement data processing. The Rust generator and static builder make
    the mesh; init-source supplies meteorology; forecast rechecks admissions.
    """
    import datetime
    import os
    import sys
    import time
    from . import card_fit, mesh_point, mesh_rows
    from .engines import MESH, STATIC, resolve
    from .swath.sizing import dry_run
    from .vertical_spec import VerticalSpec

    # A drawn core on a globe is a mesh row (woof.hex.mesh_ask): the outline, held fine, with the
    # rings grown around it.  RETIRED 2026-11-18: the refusal that sent a caller to author the
    # generator's spec by hand ("--global-mesh takes a drawn core as a --spec").
    drawn = getattr(arguments, "shape", None) is not None or getattr(arguments, "ellipse", None) is not None
    if (arguments.point is not None or drawn) and arguments.spec is not None:
        raise MpasPortError("--spec and --point (or --shape/--ellipse) are mutually exclusive")
    if getattr(arguments, "run", False) and getattr(arguments, "source", None):
        # An ICON-family start on RUC needs gpuwm 3.0.15 (init_sources.ICON_RUC_GPUWM): refused before the mesh.
        from .global_door import forecast_arg_physics
        from .init_sources import require_icon_ruc_engine
        require_icon_ruc_engine(arguments.source, forecast_arg_physics(suite_forecast_args(arguments)).get("suite"))
    if getattr(arguments, "run", False):
        # P3 or ISHMAEL with convection on a woof that cannot number convective ice (woof.hex.convective_ice).
        from .convective_ice import require_forecast_args
        require_forecast_args(suite_forecast_args(arguments))
    # The generator's words for a geometry other than its default: given to every build, the rotation
    # template's and the dry run, so the plan counts the mesh that geometry builds.
    generator_words: list[str] = []
    if arguments.spec is not None:
        spec = dict(_load(arguments.spec))
        from . import mesh_ask

        if mesh_ask.is_row(spec):
            # A mesh row: its zones, grading and fitted background, as the generator's spec.
            try:
                asked = mesh_ask.expand(spec, geometry=getattr(arguments, "geometry", None),
                                        ramp_onset=getattr(arguments, "ramp_onset", None))
            except mesh_ask.MeshAskRefusal as error:
                raise MpasPortError(str(error)) from error
            if asked["cut"] is not None:
                raise MpasPortError(
                    "this mesh row is a region (it has a rim and a cut); --global-mesh runs a whole globe. "
                    "Drop --global-mesh for the limited-area road, or make the row's domain a globe")
            for note in asked["notes"]:
                print(f"mesh row: {note}", flush=True)
            spec = asked["spec"]
            generator_words = list((asked.get("generator") or {}).get("words", ()))
        else:
            generator_words = door_generator_words(arguments)
    elif arguments.point is not None or drawn:
        # Geometry 2 builds every request as a row: one region a zone, any ratio of spacings, no ladder.
        if drawn or mesh_point.arguments_ask_more(arguments) or mesh_point.arguments_geometry(arguments) == 2:
            asked = mesh_point.expand_arguments(arguments, globe=True)
            for note in asked["notes"]:
                print(f"mesh row: {note}", flush=True)
            spec = asked["spec"]
            generator_words = list((asked.get("generator") or {}).get("words", ()))
        else:
            spec = mesh_point.ladder_spec(
                mesh_point.parse_point(arguments.point), fine_dx_m=arguments.fine_dx_m,
                radius_km=arguments.radius_km, background_km=arguments.background_km,
                transition_factor=arguments.transition_factor, ring_factor=arguments.ring_factor,
                name=arguments.name)
    else:
        raise MpasPortError("--global-mesh requires --spec, --point, --shape or --ellipse")
    regions = spec.get("regions") or []
    finest = min([float(spec["background_km"])] + [float(r["spacing_km"]) for r in regions]) * 1000
    if not math.isfinite(finest) or finest <= 0:
        raise MpasPortError("the finest mesh spacing must be finite and positive")
    # No --card: the card in this computer, by what is free on it now.
    # THE BREAKAGE THIS PREVENTS (0.7.13): the globe stopped with "--global-mesh requires --card", on a computer whose
    # card the driver names.
    card = mesh_point.resolve_card(arguments.card) or mesh_point.installed_card()
    if card is None and not getattr(arguments, "run", False):
        card = mesh_point.resolve_card("32gb")
        card["assumed"] = True
        print("No card can be read in this computer: the memory and time below are for a 32 GB card (--card 24gb sizes "
              "another).", file=sys.stderr, flush=True)
    if card is None:
        raise MpasPortError("no NVIDIA card can be read in this computer, so there is nothing to run the forecast on; "
                            "woof hex doctor says what is missing. --card 24gb sizes the run for the card it will use")
    vertical = (arguments.vertical_spec or
                Path(__file__).with_name("data") / "countries" / "tc55-v1.json").resolve()
    levels = mesh_levels = VerticalSpec.from_file(vertical).n_vert_levels
    from .mpas_defaults import default_dt_seconds
    dt = float(default_dt_seconds(finest)["dt_seconds"])
    # The physics and the card count the forecast will run, priced before anything is built (a plan priced on
    # another route's runs, with no card count, said a 417,810-cell globe fit two 32 GB cards: card_fit).
    from .global_door import forecast_arg_physics as planned_physics
    from .multi_member import argv_physics_route
    from .physics_default import ensure as with_default_physics
    # No physics named: the hex default the forecast will take (woof.hex.physics_default), its profile included, so a 3 km
    # zoom globe is priced on the storm physics it runs (hex 0.4.10 review: the plan said 28,715 MiB of plain
    # convection_permitting per card for a forecast that ran the aerosol profile).
    # No source named: the start is chosen before the price, because a plain run's physics follows it, and a plan
    # chooses as its run does.
    # THE BREAKAGE THIS PREVENTS (0.7.13): the guide's own first plan, which names no source, was priced on a suite the
    # run does not take: 10,062 MiB where the GFS run of the same 63,274 cells asks 14,972.
    running, priced_source, automatic = bool(getattr(arguments, "run", False)), arguments.source, None
    latest = str(arguments.cycle or "").lower() == "latest"
    if not arguments.source and (arguments.cycle or not running):
        from .init_sources import load_table as source_rows
        automatic = automatic_source(arguments, spec, source_rows(arguments.source_table))
        priced_source = automatic["source"]
        if running:
            arguments.source = priced_source
            print(f"SOURCE {arguments.source} (automatic: no --source was named; {automatic['why']})", flush=True)
    given = list(getattr(arguments, "forecast_arg", None) or ())
    arguments.forecast_arg = suite_forecast_args(arguments)
    if latest and running:
        from .global_cycle import resolve_cycle_argument
        from .init_sources import load_table as source_rows, resolve_source as source_row
        rows = source_rows(arguments.source_table)
        resolve_cycle_argument(arguments, row=source_row(rows, arguments.source),
                               lead_hours=int(getattr(arguments, "lead_hours", 0) or 0),
                               say=lambda text: print(f"CYCLE {text}", flush=True))
    # A plain run from a source with a gfs_v17 start runs gfs_v17, by the rule and with the words `global` uses
    # (global_door.global_default_suite); the line names the earlier default's flags. An explicit suite wins.
    from .global_door import global_default_suite
    named_flags = [str(item) for item in getattr(arguments, "forecast_arg", None) or ()]
    earlier = with_default_physics(named_flags, finest)[len(named_flags):]
    chosen_suite = global_default_suite(arguments, {"route": argv_physics_route([*named_flags, *earlier])},
                                        {"nominal_dx_m": finest}, source=priced_source or "", earlier=earlier)
    plan_flags = with_default_physics([str(item) for item in getattr(arguments, "forecast_arg", None) or ()], finest)
    from .mpasphys.forecast_v842 import forecast_args_slot_refusal
    refusal = forecast_args_slot_refusal(plan_flags, nominal_dx_m=finest, cards=getattr(arguments, "cards", None))
    if refusal is not None:
        # The forecast door's own refusal, read before the mesh and any download, as `regional` and `global` read it.
        raise MpasPortError(refusal + " Nothing was built or downloaded.")
    planned = planned_physics(plan_flags)
    from .physics_default import say
    say("mesh-plan", getattr(arguments, "forecast_arg", None), finest)
    from .mpasphys.rrfs.cold_start_rrfs import producer_for_suite
    producer = producer_for_suite(planned.get("suite"))
    if producer:
        # The suite replaces the generic vertical at init; price the grid the forecast actually reads.
        levels = int(producer[1]["vertical"]["levels"])
    physics = {"route": argv_physics_route(plan_flags), "suite": planned.get("suite"),
               "profile": planned.get("profile")}
    # A zoom-globe ensemble (--members, global_ensemble.ZoomEnsemble): the plan prices ONE member on the cards it
    # spans (--cards-per-member, else 1 and more only when one card cannot hold it); --cards are the ensemble's queues.
    from .global_ensemble import zoom_ensemble_door
    zoom = zoom_ensemble_door(arguments)
    from .physics_default import forecast_step as _forecast_step

    def suite_plan(suite: str) -> dict[str, Any]:
        """One suite of a mixed-physics ensemble (--member-physics, a roster's rows): its forecast words, and what
        prices it."""
        named = [f"--physics-suite={suite}" if item == f"--physics-suite={arguments.physics_suite}" else item
                 for item in (str(item) for item in getattr(arguments, "forecast_arg", None) or ())]
        words = with_default_physics(named, finest)
        chosen = planned_physics(words)
        own = producer_for_suite(chosen.get("suite"))
        stepped = _forecast_step(chosen, dt, finest)
        return {"words": words, "levels": int(own[1]["vertical"]["levels"]) if own else int(mesh_levels),
                "suite": chosen.get("suite"), "profile": chosen.get("profile"), "route": argv_physics_route(words),
                "dt_seconds": float(stepped["dt_seconds"]) if stepped.get("dt_seconds") else dt}

    asked_span = str(getattr(arguments, "cards_per_member", "auto") or "auto")
    cards = (plan_cards(arguments, plan_flags) if zoom is None else
             int(asked_span) if asked_span.isdigit() else 1)
    # Nobody named the cards: this computer's own are counted once the mesh is (own_cards, below).
    unnamed = (zoom is None and getattr(arguments, "cards", None) is None and samehost_cards(plan_flags) is None
               and card.get("ordinal") is not None)
    lts_mode = fullstep_lts_mode(plan_flags)
    coarsest = max([float(spec["background_km"])] + [float(r["spacing_km"]) for r in regions]) * 1000
    if lts_mode == "shadow" and coarsest > finest:
        # Read here, before the price, the mesh, the static and the init: the forecast reads it again at its start.
        from .fullstep_lts_dispatch import shadow_start_refusal
        pin_refusal = shadow_start_refusal(mode=lts_mode, max_rate=flag_value(plan_flags, "--fullstep-lts-max-rate"))
        if pin_refusal is not None:
            raise MpasPortError(pin_refusal)
    if getattr(arguments, "template_only", False):
        if arguments.run or not arguments.generate or arguments.out_dir is None:
            raise MpasPortError("--template-only takes --generate --out-dir and no --run")
        if concentric_cap_center(spec) is None:
            raise MpasPortError("--template-only needs a spec whose regions are caps about one centre (a --point "
                                "ladder): no other spec is rotated, so its template would never be used")
    if arguments.run:
        if not arguments.generate or arguments.out_dir is None:
            raise MpasPortError("--run requires --generate --out-dir")
        if not arguments.cycle:
            raise MpasPortError("--run requires --cycle")
        from .init_sources import Cycle, load_table, resolve_source, resolve_writer, resolve_vtable
        issued = Cycle.parse(arguments.cycle)
        lead = int(getattr(arguments, "lead_hours", 0) or 0)
        if lead < 0:
            raise MpasPortError(f"--lead-hours {lead} is negative; it is the forecast hour of --cycle the run starts from")
        if getattr(arguments, "from_last_hour", False):
            from .source_horizon import SourceHorizonError, resolve_lead
            try:
                lead = resolve_lead(resolve_source(load_table(arguments.source_table), arguments.source),
                                    issued.when, lead, True)
            except SourceHorizonError as error:
                raise MpasPortError(str(error)) from None
            arguments.lead_hours = lead
        # The run starts at that forecast hour: the init is the hour's forecast (init-source --lead-hours, which
        # checks it against the source row's cadence and horizon), and a globe needs no boundaries.
        cycle = Cycle(issued.when + datetime.timedelta(hours=lead))
        issued_label = f"{arguments.cycle} f{lead:03d}" if lead else arguments.cycle
        source_table = load_table(arguments.source_table)
        source = resolve_source(source_table, arguments.source)
        from .init_sources import admit_column_top, admit_cycle, require_engine_for, ruc_soil_row
        from .physics_default import start_physics

        start_row = ruc_soil_row(source_table, source, **start_physics(arguments.forecast_arg))
        if start_row is not source:
            arguments.source, source = start_row["id"], start_row

        require_engine_for(source)
        # Refused before minutes of mesh and static: a cycle the source never posted or posted without what
        # the init needs (the row's cycles block).
        from .blend_start import blend_members, blend_rows, effective_row
        horizon_cycle, horizon_lead = issued, lead
        # The member the forecast horizon is read against: a blend's outside half's own member.
        horizon_member = arguments.member
        if source.get("blend"):
            outside, inside = blend_rows(source_table, source)
            admit_cycle(inside, issued)
            # Each half's member against its own row (--member the inside's, --outside-member the outside's), before
            # minutes of mesh and static.
            if zoom is None:  # an ensemble admits each member through the blend in its plan (ZoomEnsemble.plan)
                horizon_member = blend_members(source, inside, outside, arguments)["outside"]
            outside_issued = Cycle.parse(arguments.boundary_cycle or arguments.cycle)
            from .regional_door import admit_boundary_cycle
            admit_boundary_cycle(outside, outside_issued)
            admit_column_top(outside, outside_issued, planned_physics(arguments.forecast_arg).get("suite"))
            outside_lead = int((cycle.when - outside_issued.when).total_seconds() // 3600)
            if outside_lead < 0:
                raise MpasPortError(f"{outside['id']} outside cycle is later than the run's start")
            from .init_sources import template_context
            if zoom is None or not outside.get("members"):  # an ensemble's members are checked one by one (plan)
                template_context(outside_issued, outside, horizon_member, outside_lead)
            horizon_cycle, horizon_lead = outside_issued, outside_lead
            # A refined core the inside source's map gives no weight is refused here, before the mesh, the static and
            # the decode stage's downloads.  THE BREAKAGE THIS PREVENTS: a zoom over London sent `--source hrrr-gfs`
            # by hand fetched GFS and HRRR beside the mesh and was refused only at the init (the init's own check
            # needs the mesh), minutes and a gigabyte later.  The cap is the core's reach (radius and transition), so
            # nothing the init would take is refused.
            from .blend_start import blend_block, cap_region, core_cap, region_outside_refusal
            centre, reach = core_cap(spec)
            if centre is not None:
                refusal = region_outside_refusal(
                    cap_region(centre, reach, kind="refined core"), Path("the zoom globe"),
                    inside["intermediate"]["row"], float(blend_block(source)["taper_km"]), source["id"],
                    inside["id"], outside["id"])
                if refusal:
                    raise MpasPortError(refusal)
        elif arguments.boundary_cycle:
            raise MpasPortError("--boundary-cycle applies to a named blend source on a globe")
        elif (getattr(arguments, "outside_member", None) is not None
              or getattr(arguments, "start_condensate", None) == "companion"):
            raise MpasPortError("--outside-member and --start-condensate apply to a named blend source on a globe "
                                "(refs-gfs, refs-gefs, hrrr-gefs)")
        admit_cycle(source, issued)
        admit_column_top(source, issued, planned_physics(arguments.forecast_arg).get("suite"))
        if zoom is not None:
            # Every member's row, member and clock, refused here before minutes of mesh and static.
            zoom.plan(source_table, source, issued, lead)
        source = effective_row(source_table, source)
        resolve_writer(None)
        resolve_vtable(source)
        from .source_horizon import beyond_source, label as horizon_label
        extension = beyond_source(source, horizon_cycle.when, horizon_lead, arguments.hours)
        if extension and not getattr(arguments, "brand", None):
            # Every sounding of a run past its source says so, top right (the host's own --brand wins).
            from .source_horizon import brand as horizon_brand
            arguments.brand = horizon_brand(f"{arguments.source} {issued_label}", extension)
        issued_label = horizon_label(issued_label, extension)
        if lead and (zoom is None or not source.get("members")):
            from .init_sources import template_context

            # Refused here, before minutes of mesh and static: a lead off the row's cadence or past its horizon.
            template_context(horizon_cycle, source, horizon_member, horizon_lead)
        seconds = arguments.hours * 3600
        cadence_named = arguments.history_every_minutes is not None
        if not cadence_named and math.isfinite(seconds) and seconds > 0:
            # Fitted to the run, as the global door fits its rows'.  THE BREAKAGE THIS PREVENTS (0.7.14): the
            # three-hour default refused every zoom globe whose run was not a multiple of it (4 h, 10 h).
            arguments.history_every_minutes = _zoom_cadence(arguments.hours, dt)
        cadence = (arguments.history_every_minutes or 0) * 60
        if (not math.isfinite(seconds) or seconds <= 0 or cadence <= 0 or
                abs(seconds / cadence - round(seconds / cadence)) > 1e-8 or
                abs(cadence / dt - round(cadence / dt)) > 1e-8):
            raise MpasPortError("history cadence must divide the positive run length in whole timesteps")
    engine = resolve(MESH, arguments.mesh_exe)
    sizing = (dry_run(spec, engine=engine, generator_words=generator_words) if generator_words
              else dry_run(spec, engine=engine))
    # The step the named suite's forecast takes (hrrrv5: NOAA's deck step, physics_default.forecast_step), so the
    # plan prices that step's count; `dt` stays the mesh's own step for the row and the admission.
    from .global_door import forecast_arg_physics as _named_physics
    plan_step = _forecast_step(_named_physics(plan_flags), dt, finest)
    plan_dt = float(plan_step["dt_seconds"]) if plan_step.get("dt_seconds") else dt
    pricing = dict(card=card, levels=levels, dt_seconds=plan_dt, hours=arguments.hours,
                   budget_mib=None if arguments.vram_gib is None else arguments.vram_gib * 1024,
                   suite=physics["suite"], route=physics["route"], profile=physics["profile"],
                   fullstep_lts=lts_mode, numerics=card_fit.forecast_numerics(plan_flags))
    fit = card_fit.predict(sizing["predicted_cells"], cards=cards, **pricing)
    ordinals = list(range(cards))
    if unnamed:
        ordinals = own_cards(sizing["predicted_cells"], card, pricing, plan_flags)
        if len(ordinals) != cards:
            cards = len(ordinals)
            fit = card_fit.predict(sizing["predicted_cells"], cards=cards, **pricing)
    # The forecast runs on the cards priced: --cards N with no --samehost-devices of the caller's passes 0..N-1.
    samehost = ([] if zoom is not None or cards == 1 or samehost_cards(plan_flags) is not None else
                ["--samehost-devices=" + ",".join(map(str, ordinals))])
    for suite in zoom.suites() if zoom is not None else ():
        # Members with physics of their own: the plan prices the member that needs the most memory.
        one = suite_plan(suite)
        own = {**pricing, **{key: one[key] for key in ("levels", "dt_seconds", "suite", "route", "profile")},
               "numerics": card_fit.forecast_numerics(one["words"])}
        priced = card_fit.predict(sizing["predicted_cells"], cards=cards, **own)
        if priced["required_free_mib"] > fit["required_free_mib"]:
            fit, pricing = priced, own
    fit.update(card_fit.by_card_count(sizing["predicted_cells"], **pricing))
    largest = None
    if not fit["fits"] and zoom is None:
        largest = largest_core_km(arguments, lambda count: card_fit.predict(count, cards=cards, **pricing)["fits"])
        if largest and getattr(arguments, "shrink_radius", False):
            # No radius was asked for (`woof hex zoom`): the run takes the largest core this card holds.
            print(f"A fine area of {arguments.radius_km:g} km needs {fit['required_free_mib']:,.0f} MiB and "
                  f"{fit['budget_mib']:,.0f} is there, so this run's reaches {largest:g} km (--radius-km names another).",
                  flush=True)
            arguments.radius_km, arguments.shrink_radius, arguments.forecast_arg = largest, False, given
            return run_global_mesh(arguments)
    if zoom is not None:
        if not fit["fits"] and not asked_span.isdigit() and fit.get("fewest_cards_that_fit"):
            # One card cannot hold a member: each member spans the fewest cards that do (its same-host ranks).
            cards = int(fit["fewest_cards_that_fit"])
            fit = card_fit.predict(sizing["predicted_cells"], cards=cards, **pricing)
            fit.update(card_fit.by_card_count(sizing["predicted_cells"], **pricing))
        queues = int(arguments.cards) if getattr(arguments, "cards", None) else None
        if queues is not None and queues < cards:
            raise MpasPortError(f"a member spans {cards} cards (--cards-per-member, or the fewest that hold it) and "
                                f"--cards gives the ensemble {queues}; give --cards {cards} or more")
        zoom.info.update(cards_per_member=cards, cards=queues, predicted_cells=sizing["predicted_cells"],
                         levels=levels, route=physics["route"])
    receipt: dict[str, Any] = {
        "schema": "gpuwm-hex.global-vr/v1", "status": "planned", "spec": spec,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sizing": sizing, "prediction_before_generation": fit,
        "vertical_spec": str(vertical), "stages": [],
    }
    if generator_words:
        receipt["generator_words"] = list(generator_words)
    if automatic is not None:
        receipt["source_choice"] = automatic
    if getattr(arguments, "default_suite_words", None):
        receipt["physics_choice"] = dict(arguments.default_suite_words)  # the suite line: which suite and why
    # The step the forecast will run, said in the plan (before generation it is checked against the limit a
    # build of this geometry holds; the ADMIT and STEP lines after generation use the mesh's measured one).
    receipt["planned_forecast_step"] = plan_step
    if arguments.json:
        print(receipt_json(receipt, indent=2, sort_keys=True))
    else:
        print("\n".join(globe_plan_lines(
            spec, fit, card=card, finest_m=finest, step=plan_step, step_seconds=plan_dt,
            source=arguments.source or priced_source, named_source=bool(arguments.source))), flush=True)
        if arguments.run:
            from .global_door import history_disk_words
            disk = history_disk_words(
                fit["cells"], levels, arguments.hours, arguments.history_every_minutes, fit["physics"]["suite"],
                arguments.out_dir or Path("."), profile=fit["physics"].get("profile"),
                members=len([m for m in zoom.members if not m.get("refused")]) if zoom is not None else 1)
            print("  history     " + disk.removeprefix("history: "), flush=True)
        if largest:
            print(f"              the largest fine area it holds: --radius-km {largest:g}", flush=True)
        if not fit["fits"] and chosen_suite:
            # The other suite this globe runs from the same start, where it holds the mesh and the default does not.
            other = planned_physics([*named_flags, *earlier])
            priced = card_fit.predict(sizing["predicted_cells"], cards=cards, **{
                **pricing, "suite": other.get("suite"), "profile": other.get("profile"), "route": "mpas",
                "numerics": card_fit.forecast_numerics([*named_flags, *earlier])})
            if priced["fits"]:
                print(f"              with {arguments.default_suite_words['earlier_words']} it needs "
                      f"{priced['required_free_mib']:,.0f} MiB: fits", flush=True)
        if zoom is not None:
            print(f"  ensemble    {len([m for m in zoom.members if not m.get('refused')]) or 'the'} member(s), "
                  f"each as above on {cards} card{'s' if cards > 1 else ''}, over "
                  f"{zoom.info.get('cards') or 'the visible'} card queue(s) (experimental)", flush=True)
    if arguments.out is not None:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(receipt_json(receipt, indent=2, sort_keys=True) + "\n")
    if not arguments.generate:
        return 0
    if not fit["fits"] and not card.get("assumed") and (running or arguments.card):
        fewest = fit["fewest_cards_that_fit"]
        raise MpasPortError(
            f"This globe needs {fit['required_free_mib']:,.0f} MiB free on "
            f"{'the card' if cards == 1 else f'each of {cards} cards'}, and {fit['budget_mib']:,.0f} MiB is there "
            f"({fit['budget_basis']}). "
            + (f"It fits {fewest} cards: pass --cards {fewest}. " if fewest else "")
            + (f"The largest core this card holds is --radius-km {largest:g}. " if largest else "")
            + "A smaller core or a coarser --fine-dx-m also makes it fit"
            + (f". gfs_v17 is this run's default, not a suite it named: "
               f"{arguments.default_suite_words['earlier_words']} runs the mesh's earlier default "
               f"({arguments.default_suite_words['earlier']}), and the plan prices that with the same words"
               if chosen_suite else "")
            + ". Nothing was built or downloaded.")
    if arguments.out_dir is None:
        raise MpasPortError("--global-mesh --generate requires --out-dir")
    root = arguments.out_dir.expanduser().absolute()
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / "global-vr-receipt.json"
    if receipt_path.exists():
        raise MpasPortError(f"{receipt_path} exists; use a fresh --out-dir to preserve its evidence")
    spec_path, grid, static = [root / name for name in ("resolution-spec.json", "mesh.grid.nc", "mesh.static.nc")]
    rows_file = root / mesh_rows.MESH_ROWS_FILENAME
    for path in (spec_path, grid, static, rows_file):
        if path.exists():
            raise MpasPortError(f"{path} exists; use a fresh --out-dir")
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    receipt["spec_sha256"] = mesh_rows.sha256_file(spec_path)
    receipt["vertical_spec_sha256"] = mesh_rows.sha256_file(vertical)
    receipt["rows_file"] = str(rows_file)
    from . import start_corrections
    from .global_door import forecast_arg_physics as run_physics
    env = {**os.environ, **start_corrections.environment(run_physics(suite_forecast_args(arguments)).get("mode"))}
    if unnamed and cards == 1 and ordinals[0] != 0:
        # The freest card is not the first: the forecast sees that one alone.
        from .global_door import one_card_visible
        env["CUDA_VISIBLE_DEVICES"] = one_card_visible(str(ordinals[0]))
    receipt["numerics_environment"] = {k: env.get(k) for k in ("WOOF_HEX_NUMERICS", "GPUWM_WRF_EXACT", "WOOF_HEX_CUDA_GRAPHS")}
    if arguments.run:
        # The hours past the source's last forecast hour, named (None when the source covers the run).
        receipt["lead_hours"] = lead
        receipt["beyond_source"] = extension
    started = time.monotonic()

    def save() -> None:
        receipt["wall_seconds"] = round(time.monotonic() - started, 3)
        pending = receipt_path.with_suffix(".json.pending")
        pending.write_text(receipt_json(receipt, indent=2, sort_keys=True, default=str) + "\n")
        pending.replace(receipt_path)
        from .forecast_resume import leave_door
        leave_door(root)

    def stage(name: str, argv: list[Any]) -> dict[str, Any]:
        receipt["status"] = "running"
        receipt["active_stage"] = name
        # The stage's argv is on the receipt BEFORE the stage runs: a door that
        # joins the live run (woof hex add-nest at +3 h) reads the forecast's
        # folder, mesh, init, start and hours from it.  "stages" gains the row
        # only when the stage ends, so reading that alone refused every
        # mid-run add (shapes 2-3 checker, 2026-10-23).
        receipt.setdefault("started_stages", {})[name] = {
            "argv": [str(a) for a in argv],
            "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        save()
        print(f"STAGE {name}", flush=True)
        result = card_fit.run_stage([str(a) for a in argv], name=name, directory=root / "logs", env=env)
        receipt["stages"].append(result)
        save()
        if result["returncode"]:
            raise MpasPortError(f"{name} exited {result['returncode']}; log {result['log']}")
        return result

    from .physics_default import ensure, init_flags
    extra = ensure([str(item) for item in getattr(arguments, "forecast_arg", None) or ()], finest)
    prefix = [sys.executable, "-m", "woof.hex.cli"]
    prefetch = None
    live_export = None
    # The forecast's own outcome, for the live export. THE BREAKAGE THIS PREVENTS (both-routes matrix, woof hex
    # 0.4.14 candidate, 2026-11-06): one products view refused after a finished forecast, and the failure path told the
    # live export the forecast had failed, so it was stopped within 30 s instead of exporting the last frames it had
    # still to close: a map failure took the run's export with it.
    forecast_finished = False

    def stopped(reason: str) -> None:
        receipt.update(status="stopped", error=reason)
        save()
        if getattr(zoom, "status", None) is not None:
            zoom.status.stopped(reason)

    from . import run_stop
    stops = run_stop.take(None, command="mesh-plan", work=root, receipt=stopped)
    try:
        if arguments.run:
            from .drawing_programs import launch_check
            receipt["drawing_programs"] = launch_check()
        static_engine = resolve(STATIC, arguments.static_exe)
        from .door_geography import stage_door_geography
        stage_door_geography(arguments.geog)
        geog = mesh_point.resolve_geog(arguments.geog)
        generator_receipt = root / "mesh-generator.json"
        static_receipt = root / "mesh-static.json"
        receipt["engines"] = {
            "mesh": {"path": str(engine), "sha256": mesh_rows.sha256_file(engine)},
            "static": {"path": str(static_engine), "sha256": mesh_rows.sha256_file(static_engine)}}
        # The mesh and its static depend on the spec and the geography alone, never the cycle: a premade library
        # entry (woof.hex.prep_store, WOOF_HEX_PREP_STORE: a directory or an S3 ticket) is fetched instead of built,
        # byte-identical by its SHA-256. Measured on 2026-10-23: the 60->15 km globe's mesh and static
        # took minutes to build and a library fetch takes seconds.
        from . import prep_store

        def stored_stage(name: str, argv: list[Any]) -> None:
            if name.startswith("mesh"):
                return generated_stage(name, argv)
            got = prep_store.run_or_fetch(argv, runner=lambda a: stage(name, a))
            if got.get("source") == "store":
                receipt["stages"].append({"name": name, "source": "store", "key": got.get("key"),
                                          **{k: v for k, v in got.items() if k in ("bytes", "seconds", "transfer_seconds", "store")}})
                save()
                print(f"STAGE {name} from the library ({got.get('key', '')[:12]})", flush=True)

        def generated_stage(name: str, argv: list[Any]) -> None:
            # A generator ask its coarse seeding cannot close is asked again with a fraction of a per cent more cells
            # (mesh_ask.reseeded_generator_argv, render-anywhere item 1), then refused with a change that builds it.
            from .mesh_ask import reseed_refusal, reseeded_generator_argv

            tried: list[int] = []
            current = list(argv)
            while True:
                try:
                    got = prep_store.run_or_fetch(current, runner=lambda a: stage(name, a))
                    break
                except MpasPortError as refusal:
                    log = root / "logs" / f"{name}.log"
                    said = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else str(refusal)
                    again = reseeded_generator_argv(argv, said, len(tried))
                    if again is None:
                        if tried:
                            raise MpasPortError(f"{refusal}. {reseed_refusal(tried)}") from None
                        raise
                    tried.append(int(again[again.index("--cells") + 1]))
                    receipt.setdefault("mesh_reseeds", []).append(
                        {"stage": name, "cells": tried[-1], "why": "non-manifold vertex at the coarsest level"})
                    print(f"STAGE {name}: the generator could not seed this ask (a non-manifold vertex at its "
                          f"coarsest level); asking again with {tried[-1]:,} cells", flush=True)
                    current = again
            if got.get("source") == "store":
                receipt["stages"].append({"name": name, "source": "store", "key": got.get("key"),
                                          **{k: v for k, v in got.items() if k in ("bytes", "seconds", "transfer_seconds", "store")}})
                save()
                print(f"STAGE {name} from the library ({got.get('key', '')[:12]})", flush=True)

        if arguments.run and zoom is not None:
            # Every member's fetch and decode beside the mesh and static, each start's init once the static exists
            # (global_ensemble.ZoomEnsemble.start): the one-member prefetch below, once per distinct start.
            # A blend's words every member's init takes, as the one-member door passes them (its outside member when
            # the members are the inside row's, the condensate choice, one companion cache for all the members of a
            # cycle, and the fallback of a blend the door chose itself).
            from .packaged_intermediate import lends_condensate
            condensate = getattr(arguments, "start_condensate", None) or "auto"
            blended = (resolve_source(source_table, arguments.source).get("blend") or {}).get("inside")
            wet = bool(condensate != "source" and blended
                       and lends_condensate(resolve_source(source_table, blended, coverage="limited_area")))
            cache = (Path(arguments.source_cache).expanduser().absolute()
                     if getattr(arguments, "source_cache", None) is not None
                     else root / "source-cache" if wet else None)
            blend_words = [*(["--earth2-input", Path(arguments.earth2_input).expanduser().absolute()]
                             if getattr(arguments, "earth2_input", None) is not None else []),
                           *(["--outside-member", arguments.outside_member]
                             if getattr(arguments, "outside_member", None) is not None else []),
                           *(["--start-condensate", condensate] if condensate != "auto" else []),
                           *(["--source-cache", cache] if cache is not None else []),
                           *(["--blend-fallback", "outside"]
                             if (automatic or {}).get("blend") else [])]
            zoom.init_words = lambda suite: ([*init_flags(suite_plan(suite)["words"]),
                                              *producer_init_geog(suite_plan(suite)["words"], geog)] if suite else [])
            prefetch = zoom.start(prefix, ["--jobs", arguments.jobs, *init_flags(extra),
                                           *(["--boundary-cycle", arguments.boundary_cycle]
                                             if arguments.boundary_cycle else []),
                                           *(["--table", arguments.source_table] if arguments.source_table else []),
                                           *blend_words, *producer_init_geog(extra, geog)], env)
            receipt.setdefault("started_stages", {})["init-source-decode"] = {
                "starts": len(zoom.inputs), "jobs": zoom.stages["prepare"]["jobs"], "beside": ["mesh", "static"],
                "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
            save()
        elif arguments.run:
            init_common = ["init-source", "--source", arguments.source, "--cycle", arguments.cycle,
                           *(["--lead-hours", lead] if lead else []), "--out-dir", root / "init",
                           "--jobs", arguments.jobs, *init_flags(extra)]
            for path in arguments.staged:
                init_common += ["--staged", path]
            if arguments.boundary_cycle:
                init_common += ["--boundary-cycle", arguments.boundary_cycle]
            if arguments.source_table:
                init_common += ["--table", arguments.source_table]
            if arguments.member is not None:
                init_common += ["--member", arguments.member]
            if getattr(arguments, "outside_member", None) is not None:
                init_common += ["--outside-member", arguments.outside_member]
            if (getattr(arguments, "start_condensate", None) or "auto") != "auto":
                init_common += ["--start-condensate", arguments.start_condensate]
            if getattr(arguments, "source_cache", None) is not None:
                init_common += ["--source-cache", Path(arguments.source_cache).expanduser().absolute()]
            if getattr(arguments, "earth2_input", None) is not None:
                init_common += ["--earth2-input", Path(arguments.earth2_input).expanduser().absolute()]
            if automatic is not None and automatic.get("blend"):
                # Chosen by the door, not by name: if the inside half fails the run still starts, from the outside
                # row alone, and the init's receipt and stderr say so (blend_start --blend-fallback outside).
                init_common += ["--blend-fallback", "outside"]
            # A suite whose init has its own producer (hrrrv5, rrfs_*) builds its own static from the geography
            # (init_sources.producer_geog_flags): the zoom globe hands the init the geography its static was built from.
            init_common += producer_init_geog(extra, geog)
            # The source fetch and decode need no mesh: they run beside the mesh and static (U-H6: 13.4 s that
            # started only after a 57.9 s static on the production zoom globe), and init-source --from-decoded
            # builds the init from them once the static exists.
            prefetch = card_fit.start_stage([*prefix, *init_common, "--stop-after", "decode"],
                                            name="init-source-decode", directory=root / "logs", env=env)
            receipt.setdefault("started_stages", {})["init-source-decode"] = {
                "argv": prefetch.argv, "started_utc": prefetch.started_utc, "beside": ["mesh", "static"]}
            save()
        mesh_argv = [engine, "--spec", spec_path, "--out", grid, "--receipt", generator_receipt, *generator_words]
        from .moving_members import TEMPLATE_CENTER, _near_antipode

        centre = concentric_cap_center(spec)
        template_only = bool(getattr(arguments, "template_only", False))
        exact = None if centre is None or template_only else prep_store.fetch_only(mesh_argv)
        if exact is not None:
            receipt["stages"].append({"name": "mesh", "source": "store", "key": exact.get("key"),
                                      **{k: v for k, v in exact.items()
                                         if k in ("bytes", "seconds", "transfer_seconds", "store")}})
            save()
            print(f"STAGE mesh from the library ({exact.get('key', '')[:12]})", flush=True)
        elif centre is None or (not template_only and _near_antipode(centre, TEMPLATE_CENTER)):
            stored_stage("mesh", mesh_argv)
        else:
            import hashlib

            from .moving_mesh import rotate_grid

            began = time.monotonic()
            folder = root / "template"
            folder.mkdir()
            template = rotation_template_spec(spec)
            template_spec = folder / "rotation-template.spec.json"
            template_spec.write_text(json.dumps(template, indent=2, sort_keys=True) + "\n")
            template_grid = folder / "rotation-template.grid.nc"
            template_receipt = folder / "rotation-template-mesh.json"
            stored_stage("mesh-template", [engine, "--spec", template_spec, "--out", template_grid,
                                           "--receipt", template_receipt, *generator_words])
            template_sha = mesh_rows.sha256_file(template_grid)
            if template_only:
                receipt["template"] = {"spec": template, "grid": str(template_grid), "sha256": template_sha}
                receipt["status"] = "template"
                receipt.pop("active_stage", None)
                save()
                print(f"RECEIPT {receipt_path}", flush=True)
                return 0
            # The same template and point give the same bytes, so the static's prep-store key repeats.
            file_id = hashlib.sha256(f"{template_sha} {centre[0]!r} {centre[1]!r}".encode()).hexdigest()[:32]
            rotation = rotate_grid(template_grid, grid, start=TEMPLATE_CENTER, end=centre, file_id=file_id)
            rotation["source_sha256"] = template_sha
            generator_receipt.write_text(json.dumps({
                "schema": "gpuwm-hex.zoom-globe-rotation/v1",
                "emitted": {"path": str(grid), "sha256": rotation["sha256"]},
                "rotation": rotation,
                "template": {"spec": template, "spec_sha256": mesh_rows.sha256_file(template_spec),
                             "generator_receipt": (json.loads(template_receipt.read_text())
                                                   if template_receipt.is_file() else None)},
            }, indent=2, sort_keys=True, default=str) + "\n")
            template_grid.unlink()
            receipt["stages"].append({"name": "mesh", "source": "rotated-template",
                                      "wall_seconds": round(time.monotonic() - began, 3),
                                      "rotation_seconds": round(rotation["wall_seconds"], 3),
                                      "template_sha256": template_sha, "end_deg": list(centre),
                                      "parallelism": {"device": "CPU", "threads": 1,
                                                      "scope": "vectorised array rotation"}})
            save()
            print(f"STAGE mesh rotated from the cap-family template in {rotation['wall_seconds']:.1f} s", flush=True)
        # The GSL drag's orographic statistics (hrrrv5's bl_ugwp_gwdo) read the grid and the 30" terrain alone, so
        # they start here, beside the static and the source decode. THE BREAKAGE THIS PREVENTS (site release,
        # 10 Dec 2026, hex zoom 96 -> 3 km, hrrrv5): started after the decode and the static, their 33 s build ran
        # on the init's clock and the canary missed its 300 s click-to-first-map bar. The file's name is the mesh
        # row's (hex-vr-<spec>-<nCells>, nCells read from the grid, as the admission reads it).
        # The grid is read for the name only when the run's physics reads the statistics (a suite without the GSL
        # drag starts no job and reads nothing here).
        oro_job = oro_name = None
        from .albedo_place import builder_words
        from .ugwp_oro import forecast_args_read_ugwp
        if arguments.run and forecast_args_read_ugwp([str(item) for item in extra]):
            oro_name = f"hex-vr-{receipt['spec_sha256'][:16]}-{mesh_rows._dimensions(grid)['nCells']}"
            oro_job = orographic_statistics_job(extra, oro_name, grid, geog, root)
        kim_job = None
        if arguments.run:
            own = [suite_plan(suite)["words"] for suite in zoom.suites()] if zoom is not None else []
            kim_job = kim_statistics_job(own or [[str(item) for item in extra]], grid, geog, arguments.cycle, root)
        stored_stage("static", [static_engine, "--grid", grid, "--out", static, "--geog", geog,
                                "--nominal-dx-m", finest, "--native-init", "--native-gwd-static",
                                *builder_words([str(item) for item in extra]),
                                "--receipt", static_receipt])
        errors = mesh_point.static_coordinate_errors(grid, static)
        if errors:
            raise MpasPortError(errors[0])
        if zoom is not None and arguments.run:
            zoom.static_built(grid, static, vertical)
        # The checks go to the build log and one plain line to the console (mesh_point.BuildSteps).
        import sys
        with mesh_point.BuildSteps(root / "logs" / "mesh-build.log", sys.stdout, clock=False) as checks:
            admission = mesh_point.admit_pair(grid, static, fine_dx_m=finest, log=checks)
        dt = admission["timestep_choice"]["dt_seconds"]
        # The point fields remain descriptive legacy metadata. The complete
        # authored spec, rather than an invented cap, is the row's authority.
        shape = min(regions, key=lambda region: float(region["spacing_km"]))["shape"] if regions else {}
        point = tuple(shape.get("center_deg", [0.0, 0.0]))
        if shape.get("kind") == "spacing_grid":
            # A painted grid names no centre: its point is its finest texel.
            from .mesh_ask import shape_centre

            point = tuple(shape_centre(shape))
        row = mesh_rows.describe_resolution_spec(
            spec=spec, name=f"hex-vr-{receipt['spec_sha256'][:16]}-{admission['n_cells']}",
            grid=grid, static=static, spec_path=spec_path,
            generator_receipt=generator_receipt, static_receipt=static_receipt,
            point_deg=point, fine_dx_m=finest, core_radius_km=float(shape.get("radius_km", 0)),
            background_km=float(spec["background_km"]), dt_seconds=dt,
            n_levels=levels, admission=admission)
        mesh_rows.write_rows(rows_file, [row])
        receipt["mesh_row"] = row.as_dict()
        # The step the forecast will run on THIS mesh: the suite's deck step where the mesh's measured limit admits
        # it, else the admitted step.  Printed under ADMIT, kept in the receipt, and what the card price counts.
        courant_limit = admission["timestep_choice"].get("courant_limit_seconds")
        run_step = _forecast_step(_named_physics(plan_flags), dt, finest, courant_limit)
        from .start_wind import step_words
        run_dt = float(run_step["dt_seconds"]) if run_step.get("dt_seconds") else dt
        receipt["forecast_step"] = run_step
        if run_dt != float(dt) or "over this mesh's limit" in str(run_step.get("source")):
            print(f"STEP the forecast runs {run_dt:g} s: {run_step['source']}"
                  + (f" ({step_words(run_dt, run_step['courant_limit_seconds'])})"
                     if "margin" in run_step else ""), flush=True)
        measured_fit = card_fit.predict(row.n_cells, cards=cards, **dict(pricing, dt_seconds=run_dt))
        receipt["prediction_on_generated_mesh"] = measured_fit
        save()
        if not measured_fit["fits"]:
            raise MpasPortError("the emitted global mesh exceeds its card budget; see prediction_on_generated_mesh")
        if arguments.run and zoom is not None:
            if not cadence_named:
                arguments.history_every_minutes = _zoom_cadence(arguments.hours, run_dt)
            cadence = arguments.history_every_minutes * 60
            if abs(cadence / run_dt - round(cadence / run_dt)) > 1e-8:
                raise MpasPortError(f"history cadence does not divide the forecast's timestep {run_dt:g} s on this mesh")
            env[mesh_rows.MESH_ROWS_ENVIRONMENT] = os.pathsep.join(
                [str(rows_file), *[str(p) for p in mesh_rows.row_files()]])
            zoom.env.update(env)
            plans = {}
            for suite in zoom.suites():
                plans[suite] = suite_plan(suite)
                own_dt = plans[suite]["dt_seconds"]
                if abs(cadence / own_dt - round(cadence / own_dt)) > 1e-8:
                    raise MpasPortError(f"history cadence does not divide the timestep of {suite}, {own_dt:g} s")
                if plans[suite]["levels"] != int(levels):
                    import dataclasses
                    # A suite with levels of its own binds the shared mesh through its own runtime row.
                    own_rows = rows_file.with_name(f"mesh-rows.{suite}.json")
                    mesh_rows.write_rows(own_rows, [dataclasses.replace(
                        row, n_levels=plans[suite]["levels"], n_interfaces=plans[suite]["levels"] + 1)])
                    plans[suite]["env"] = {mesh_rows.MESH_ROWS_ENVIRONMENT: os.pathsep.join(
                        [str(own_rows), *[str(p) for p in mesh_rows.row_files()]])}
            if kim_job is not None:
                kim_job.result()
            receipt["ensemble"] = _run_zoom_ensemble(
                zoom, arguments, extra=extra, root=root, grid=grid, static=static, geog=geog, row=row, levels=levels,
                plans=plans,
                cycle=cycle, issued_label=issued_label, spec_sha=receipt["spec_sha256"], dt=dt, finest=finest,
                courant_limit=courant_limit, measured_fit=measured_fit, prefix=prefix, receipt=receipt)
            receipt["products_manifest"] = str(root / "members")
        elif arguments.run:
            if not cadence_named:
                arguments.history_every_minutes = _zoom_cadence(arguments.hours, run_dt)
            cadence = arguments.history_every_minutes * 60
            if abs(cadence / run_dt - round(cadence / run_dt)) > 1e-8:
                raise MpasPortError(f"history cadence does not divide the forecast's timestep {run_dt:g} s on this mesh")
            env[mesh_rows.MESH_ROWS_ENVIRONMENT] = os.pathsep.join(
                [str(rows_file), *[str(p) for p in mesh_rows.row_files()]])
            decoded = prefetch.finish()
            receipt["stages"].append(decoded)
            save()
            if decoded["returncode"]:
                raise MpasPortError(f"init-source-decode exited {decoded['returncode']}; log {decoded['log']}")
            # The GSL drag's orographic statistics (hrrrv5's bl_ugwp_gwdo), started beside the static and the decode
            # above, joined here after the init so the forecast never waits on them (orographic_statistics_job).
            stage("init-source", [*prefix, *init_common, "--from-decoded",
                                  "--grid", grid, "--static", static, "--vertical-spec", vertical])
            oro = finish_orographic_statistics(oro_job, extra, root)
            if kim_job is not None:
                kim_job.result()
            if oro is not None and oro_name != row.name and oro.get("method") == "hex-ugwp-oro":
                # The row's name is the file's name; the bytes do not depend on it.
                from .ugwp_oro import default_path
                named = default_path(grid, row.name)
                os.replace(oro["path"], named)
                oro["path"] = str(named)
            if oro is not None:
                receipt["orographic_statistics"] = oro
                extra += ["--orographic-statistics", oro["path"]]
                save()
            init_receipt = root / "init" / "init-source-receipt.json"
            receipt["source_binding"] = json.loads(init_receipt.read_text())
            run = root / "forecast"
            # The f000 maps the moment the first frame is written, not after the whole forecast (first_look.py);
            # both passes name the same case, so the full pass replaces the first look's pictures in place.
            from .first_look import FirstLook
            from .point_products import requested_argv
            from .products_door import label_argv
            case = f"{row.name}-{cycle.start_time[:13].replace('-', '').replace('_', '')}"
            look = FirstLook(run, grid=grid, init=root / "init" / "init.nc", start_time=cycle.start_time,
                             out=root / "products", case=case,
                             extra=[*(a for region in arguments.region for a in ("--region", region)),
                                    *label_argv(arguments), *requested_argv(getattr(arguments, "point", None))],
                             log=root / "logs" / "first-look.log")
            look.start()
            # The run's export beside the forecast, each frame as it is closed, when the host names one
            # (WOOF_HEX_EXPORT_LIVE, export_door.live_export_command): the export step after the door then takes
            # those frames instead of converting the whole run on the CPU while the cards sit idle.
            # A forecast that goes on from a checkpoint (--forecast-arg=--restart-from, a run resumed on another
            # machine) closes only the frames after it: the follower waits for those alone (export_door.resumed_frames).
            from .export_door import LiveExport, resumed_frames
            frames, follow_from = resumed_frames(extra, cycle.start_time, arguments.hours,
                                                 arguments.history_every_minutes)
            live_export = LiveExport(run, grid=grid, init=root / "init" / "init.nc", start_time=cycle.start_time,
                                     frames=frames, log=root / "logs" / "live-export.log",
                                     follow_from=follow_from).start()
            # A named suite (--forecast-arg=--physics-suite=NAME) takes the forecast door's own step for it,
            # as the global door does; the caller's flags come last and win.
            from .global_door import forecast_arg_physics
            named = forecast_arg_physics(extra)
            # The receipt names the physics the forecast ran, as the global door's does (the zoom-globe receipt
            # named none: both-routes gate, rg1).  A run that names no mode runs the forecast door's default mode
            # (correct, on both routes), so that is what the receipt says.  THE BREAKAGE THIS PREVENTS (hex-meshes-
            # sources review, 2026-10-29): '--forecast-arg=--physics-suite=convection_permitting' ran correct mode
            # but the receipt said "exact", and the one-card shapes table was read as exact-mode numbers.
            from .correct_mode import DEFAULT_PHYSICS_MODE
            receipt["physics"] = {"suite": named.get("suite") or "arwen",
                                  "mode": named.get("mode") or DEFAULT_PHYSICS_MODE,
                                  **({"profile": named["profile"]} if named.get("profile") else {}),
                                  **({"namelist": named["namelist"]} if named.get("namelist") else {})}
            # A suite run with the selector changes of one of its named variants is labelled as that variant
            # ("hrrrv5 + storm scheme"), with what differs from the suite, never as the suite alone.
            from .mpasphys.route_table import forecast_arg_overrides, named_variant
            variant = named_variant(named.get("suite"), forecast_arg_overrides(extra))
            if variant is not None:
                receipt["physics"]["variant"] = variant[0]
                receipt["physics"]["differences_from_suite"] = list(variant[1].get("differences_from_suite", ()))
                print(f"physics: {variant[0]} ({named.get('suite')} with "
                      + ", ".join(f"{k}={v}" for k, v in variant[1]["selectors"].items()) + ")", flush=True)
            from .physics_default import door_step
            # Full-step LTS: the forecast door picks the step, so its default moves onto the class clock
            # (mpas_defaults.lts_class_clock_dt); an explicit --dt here would be refused by that clock instead.
            lts = any(str(item).split("=", 1)[0] == "--fullstep-local-timestep" for item in extra)
            # A named suite takes the forecast door's step, unless this mesh's measured admission step is shorter.
            step = [] if lts else door_step(named, dt, finest, courant_limit)
            from woof.output_formats import argument_values
            extra += argument_values(arguments)
            from .wave_options import argument_values as wave_arguments
            extra += wave_arguments(arguments)
            products = [*prefix, "products", run, "--out", root / "products", "--case", case, "--jobs", arguments.jobs,
                        *label_argv(arguments), *requested_argv(getattr(arguments, "point", None))]
            for region in arguments.region:
                products += ["--region", region]
            # What is left after the forecast, for ``woof hex resume`` of a run that stopped in it (forecast_resume).
            receipt["products_command"] = [str(item) for item in products[len(prefix):]]
            save()
            measured = stage("forecast", [*prefix, "forecast", "--mesh", row.name,
                "--grid", grid, "--static", static, "--init", root / "init" / "init.nc",
                "--init-source", f"{arguments.source} {issued_label}; spec {receipt['spec_sha256']}",
                "--start-time", cycle.start_time, "--hours", arguments.hours,
                *step, "--history-every-minutes", arguments.history_every_minutes,
                "--out", run, "--scratch", root / "scratch", "--no-products", *extra, *samehost])
            forecast_finished = True
            # The forecast was the run's last GPU work; the first look's last hours and the products are CPU work in
            # Rust binaries (first_look starts every draw with no visible card), so a card queue gets its card back
            # now, before the wait for the first look, instead of after the maps (woof.hex.card_lease). THE BREAKAGE
            # THIS PREVENTS (woof hex 0.7.11 public-package chain, one RTX 5090, 18 Dec 2026): given back after
            # look.finish(), the card sat at 0 % for 3 min 51 s after the forecast ended (07:30:33Z to 07:34:24Z).
            from .card_lease import gpu_work_done
            given = gpu_work_done(env)
            receipt["card_given_back_before_products"] = receipt["card_given_back_before_first_look"] = given
            if given:
                receipt["card_given_back_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            save()
            receipt["first_look"] = look.finish()
            receipt["predicted_vs_measured"] = card_fit.comparison(measured_fit, measured)
            if look.receipt() is not None:  # the hours the first look rendered while the forecast ran keep their maps
                products += ["--live-frames", look.receipt()]
            try:
                stage("products", products)
            except MpasPortError as error:
                # The forecast is whole on disk: the run is a success that names what was not drawn.
                from .drawing_programs import finished_without
                receipt["products_missing"] = finished_without(
                    run, receipt["stages"][-1]["returncode"], out=root / "products", case=case,
                    why=str(error))["products_missing"]
            receipt["products_manifest"] = str(root / "products")
            # A view the converter refused by name, and a view left out by design, are named in the receipt with
            # why (products_door: refused_views, views_not_drawn); the run is complete with the views it made.
            try:
                drawn = json.loads((root / "products" / case / "products-manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                drawn = {}
            for key in ("refused_views", "views_not_drawn"):
                if drawn.get(key):
                    receipt[f"products_{key}"] = drawn[key]
            receipt["live_export"] = live_export.finish(forecast_ok=True)
            live_export = None
        receipt["status"] = "complete" if arguments.run else "generated"
        receipt.pop("active_stage", None)
        save()
    except BaseException as error:
        if prefetch is not None:
            prefetch.cancel()  # the door failed before the init needed it
        if live_export is not None:
            receipt["live_export"] = live_export.finish(forecast_ok=forecast_finished)
        if stops.record(error) or not isinstance(error, Exception):
            raise
        receipt["status"] = "failed"
        receipt["error"] = str(error)
        save()
        raise
    finally:
        stops.release()
    print(f"RECEIPT {receipt_path}", flush=True)
    return 0

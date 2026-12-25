"""The ``woof hex`` console script: every front door this package ships."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
from pathlib import Path
import sys
from typing import Callable, Sequence

from .errors import MpasPortError

# Every door module is imported only when its parser is built, and a door
# command builds only its own parser (``build_parser(command)``).  THE
# BREAKAGE THIS ENDS (member-leg start-up measure, RTX 5090,
# 2026-10-28): every ``woof hex forecast`` imported all 36 doors (country,
# swath, cycle, ensemble, global, ...) before the door opened, and every
# spawn compile worker of a cold start re-ran this module as ``__mp_main__``
# and so imported the forecast, init and cull doors too.  ``.mesh`` and
# ``.oracle`` stay inside the handlers that use them: the ``render`` door must
# run on a render node whose Python has neither numpy nor netCDF4.
#
# The checkout probe lives with the forecast door (``forecast_door.
# checkout_root``), stated once; the mesh defaults below are read from it on
# first use (module ``__getattr__``), not at import.
_CHECKOUT_DEFAULTS = {
    "DEFAULT_GRID": ("data", "meshes", "x1.2562", "x1.2562.grid.nc"),
    "DEFAULT_STATIC": ("data", "meshes", "x1.2562", "x1.2562.static.nc"),
    "DEFAULT_ORACLE": ("oracle", "x1.2562"),
}


def __getattr__(name: str):
    if name == "PROJECT_ROOT":
        from .forecast_door import PROJECT_ROOT

        return PROJECT_ROOT
    if name in _CHECKOUT_DEFAULTS:
        root = __getattr__("PROJECT_ROOT")
        return root.joinpath(*_CHECKOUT_DEFAULTS[name]) if root is not None else None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _require_mesh_paths(arguments: argparse.Namespace) -> None:
    for flag, value in (("--grid", arguments.grid), ("--static", arguments.static)):
        if value is None:
            raise MpasPortError(
                f"{flag} was not given and there is no default outside a source "
                "checkout.  Mesh grid and static files are external assets: "
                "woof hex ships neither and has no general fetch path for them "
                "(verify-dycore downloads only its fixed small test mesh), so a "
                "guessed default would name a file that does not exist.  Obtain "
                "the pair from the MPAS-Atmosphere mesh downloads and pass both "
                "--grid and --static explicitly (see README, 'Assets you must "
                "supply')."
            )


def _mesh(arguments: argparse.Namespace):
    from .mesh import Mesh

    _require_mesh_paths(arguments)
    return Mesh.from_netcdf(arguments.grid, arguments.static)


def version_line() -> str:
    """``woof hex X.Y.Z``: the installed distribution and its version, read from the package's own metadata."""
    from . import DISTRIBUTION_NAME, __version__

    return f"{DISTRIBUTION_NAME} {__version__}"


def installed_build() -> dict[str, object] | None:
    """The installed wheel's build identity: the SHA-256 of its dist-info ``RECORD`` (which lists every file's own
    SHA-256, so two builds of one version with any file changed differ) and the number of files it lists; ``None``
    for a source checkout with no installed distribution.

    THE BREAKAGE THIS PREVENTS (a runner on woof hex 0.7.6, 9 Dec 2026): a pre-release build and the published
    0.7.6 both said ``0.7.6`` while 85 engine files differed, and nothing in ``version`` or ``doctor`` told them
    apart; the published wheel's RECORD now names it."""

    import hashlib
    from importlib import metadata
    from . import DISTRIBUTION_NAME
    try:
        record = metadata.distribution(DISTRIBUTION_NAME).read_text("RECORD")
    except metadata.PackageNotFoundError:
        return None
    if not record:
        return None
    return {"record_sha256": hashlib.sha256(record.encode("utf-8")).hexdigest(),
            "record_files": sum(1 for line in record.splitlines() if line.strip())}


def _version(arguments: argparse.Namespace) -> int:
    from . import DISTRIBUTION_NAME, __version__
    from .forecast_door import PROJECT_ROOT
    from .turbo_controls import FAST_PATH_KNOBS

    print(
        json.dumps(
            {
                "distribution": DISTRIBUTION_NAME,
                "version": __version__,
                "build": installed_build(),
                # the environment switches this build understands beyond GPUWM_FWD_SPEED (a patched build lists more)
                "fast_path_knobs": list(FAST_PATH_KNOBS),
                "package": str(Path(__file__).resolve().parent),
                "source_checkout": (
                    str(PROJECT_ROOT) if PROJECT_ROOT is not None else None
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _mesh_check(arguments: argparse.Namespace) -> int:
    from .dual_edge_admission import DualEdgeAdmissionError, admit_dual_edges
    from .oracle import sha256_file

    if getattr(arguments, "grid_only", False):
        # A culled regional grid exists before its static does (the culler
        # emits the grid first), and refusing to examine it until a static
        # exists would leave the one file the whole regional chain builds on
        # unvalidatable at the door users are told to run first.
        if arguments.grid is None:
            raise MpasPortError(
                "--grid was not given.  --grid-only validates one grid file "
                "and there is no default outside a source checkout; pass "
                "--grid explicitly."
            )
        from .mesh import Mesh

        mesh = Mesh.from_netcdf(arguments.grid)
        static_path = None
        static_sha = None
    else:
        mesh = _mesh(arguments)
        static_path = str(Path(arguments.static).resolve())
        static_sha = sha256_file(arguments.static)
    receipt = {
        "passed": True,
        "grid": str(Path(arguments.grid).resolve()),
        "grid_sha256": sha256_file(arguments.grid),
        "static": static_path,
        "static_sha256": static_sha,
        "dimensions": {
            name: int(mesh.dimensions[name])
            for name in ("nCells", "nEdges", "nVertices", "maxEdges")
        },
        "connectivity_indexing": mesh.provenance["connectivity_indexing"],
    }
    if mesh.is_regional:
        import numpy as np

        from .mesh import (
            REGIONAL_BOUNDARY_MASK_NAMES,
            regional_boundary_mask_digest,
        )

        mask_cell = np.asarray(mesh.arrays["bdyMaskCell"])
        receipt["regional"] = {
            "boundary_zone_width": int(
                max(
                    int(np.asarray(mesh.arrays[name]).max())
                    for name in REGIONAL_BOUNDARY_MASK_NAMES
                )
            ),
            "euler_characteristic": int(
                mesh.dimensions["nCells"]
                - mesh.dimensions["nEdges"]
                + mesh.dimensions["nVertices"]
            ),
            "ring_cell_counts": [
                int(np.count_nonzero(mask_cell == ring)) for ring in range(8)
            ],
            "bdy_mask_sha256": regional_boundary_mask_digest(mesh.arrays),
        }
    # THE BREAKAGE THIS PREVENTS: a pair that passes mesh-check and then dies
    # inside step 0 of every forecast.  The registered v15.150.38857 did
    # exactly that -- this receipt said "passed": true while its worst Voronoi
    # edge was 6.5 m -- and mesh-check is the door a user is told to run
    # BEFORE anything expensive touches the mesh.  The forecast bind applies
    # the same floor; agreeing here is what makes the earlier door worth
    # running.
    try:
        admission = admit_dual_edges(
            mesh.dvEdge,
            mesh.dcEdge,
            cells_on_edge=mesh.cellsOnEdge,
            cells_on_edge_base=0,
            mesh_name=str(
                Path(arguments.grid).name
                if static_path is None
                else Path(arguments.static).name
            ),
        )
    except DualEdgeAdmissionError as error:
        receipt["passed"] = False
        receipt["dual_edge_refusal"] = str(error)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 1
    receipt["dual_edge_admission"] = admission.as_dict()
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


def _oracle_gate(arguments: argparse.Namespace) -> int:
    from .oracle import run_m1_oracle

    if arguments.fixtures is None:
        raise MpasPortError(
            "--fixtures was not given and there is no default outside a source "
            "checkout.  The M1 oracle replays source-extracted Fortran fixtures "
            "that live in the port's own checkout, not in the installed wheel; "
            "without them there is nothing to replay.  Pass --fixtures pointing "
            "at the checkout's oracle directory."
        )
    report = run_m1_oracle(_mesh(arguments), arguments.fixtures)
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return 0 if report.passed else 1


def _render(arguments: argparse.Namespace) -> int:
    from .render_door import run_render

    return run_render(arguments)


def _add_mesh_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--grid", type=Path, default=__getattr__("DEFAULT_GRID"))
    parser.add_argument("--static", type=Path, default=__getattr__("DEFAULT_STATIC"))


def _door(module: str, adder: str) -> Callable[[argparse._SubParsersAction], None]:
    """A door's parser adder, imported when (and only when) that door's parser is built."""

    def add(commands: argparse._SubParsersAction) -> None:
        getattr(importlib.import_module(module, __package__), adder)(commands)

    return add


def _add_version_parser(commands: argparse._SubParsersAction) -> None:
    version = commands.add_parser(
        "version", help="report the installed distribution and version"
    )
    version.set_defaults(handler=_version)


def _add_verify_parsers(commands: argparse._SubParsersAction) -> None:
    from .verify_dycore_door import add_verify_dycore_parser
    add_verify_dycore_parser(commands)

    from .verify_mpas import add_verify_mpas_parser
    add_verify_mpas_parser(commands)
    from .verify_mpas import run_cached_dycore
    cached = commands.choices["verify-dycore"]
    cached.set_defaults(legacy_dycore_handler=cached.get_default("handler"), handler=run_cached_dycore)
    cached.add_argument("--cached-deck", type=Path, help="verify a pinned cached dycore forecast without rebuilding native")
    cached.add_argument("--receipt", type=Path)
    cached.add_argument("--ratchet", type=Path)
    cached.add_argument("--comparator", type=Path)


def _add_mesh_check_parser(commands: argparse._SubParsersAction) -> None:
    mesh_check = commands.add_parser("mesh-check", help="validate an MPAS mesh")
    _add_mesh_paths(mesh_check)
    mesh_check.add_argument(
        "--grid-only",
        action="store_true",
        help=(
            "validate the grid file alone (a culled regional grid exists "
            "before its static does); any --static is not read in this mode "
            "and the receipt records static: null"
        ),
    )
    mesh_check.set_defaults(handler=_mesh_check)


def _add_oracle_gate_parser(commands: argparse._SubParsersAction) -> None:
    oracle_gate = commands.add_parser(
        "oracle-gate", help="replay the source-extracted Fortran M1 fixtures"
    )
    _add_mesh_paths(oracle_gate)
    oracle_gate.add_argument("--fixtures", type=Path, default=__getattr__("DEFAULT_ORACLE"))
    oracle_gate.set_defaults(handler=_oracle_gate)


def _add_render_parser(commands: argparse._SubParsersAction) -> None:
    render = commands.add_parser(
        "render",
        help="MPAS history -> product PNGs through the Rust path "
             "(rw_mpas_convert + rw_wrfbatch)",
    )
    from .render_door import add_render_arguments

    add_render_arguments(render)
    render.set_defaults(handler=_render)


#: Every door, in ``--help`` order: (the commands it registers, its adder).
#: ``build_parser(command)`` builds only the row that registers ``command``;
#: tests/test_cli_lazy_doors.py holds each row to the commands its adder
#: really registers, and a row that disagrees falls back to every door.
#: Why the order is what it is:
#:
#: * ``doctor`` early: it is the command a fresh install should reach for.
#:   This distribution cannot carry the Rust engines, the CUDA runtime or the
#:   mesh assets, so a bare ``pip install`` lands something real that is not
#:   yet able to run; doctor names that gap with the command that closes it.
#: * ``mesh-plan`` before ``mesh-check``, the order a mesh happens in: a spec
#:   is asked whether it can be built, and only then is a built mesh validated
#:   (``rw_mpas_mesh --dry-run`` sizes a spec its own build then refuses, once
#:   on pre-run arithmetic and once after 711 s of relaxation).
#: * ``intermediate`` between cull and init, where a regional case meets it: a
#:   projected product (HRRR) is resampled onto a regular lat-lon intermediate
#:   the init and boundary engines can read.
#: * ``init-source`` beside init, because it ends in init: one table-driven
#:   path from any declared source to the same init door (a new source model
#:   is a table row, not a code path).  ``lbc`` after init: it consumes the
#:   culled init.
#: * ``forecast`` between init and render: an init is what a forecast starts
#:   from and history is what a render consumes.  ``moving`` right after it
#:   (a moving run is a chain of forecasts); ``pair`` with it (it IS the
#:   forecast door, run twice and differenced); ``swath`` after it and before
#:   render, the order a cascade meets them.
#: * ``physics-resources`` right after ``physics``: the MPAS suites it lists
#:   read the tables and device maths this command builds.
#: * ``products`` after render (it drives render), ``export`` after products
#:   (products without the drawing), ``add-nest`` beside export.
#: * ``global`` and the doors after it compose every door above from a row;
#:   ``regional`` is the limited-area counterpart of ``global``.
#: * the differentiable-engine doors last (``tangent``, ``adjoint-test``, ``sensitivity``,
#:   ``param-grad``): they replay a recorded forecast with its tangent and adjoint, so they come after the
#:   doors that make forecasts.
#: * hillclimb after them: it drives the forecast and derivative doors above (experimental, off by default);
#:   ``ask`` last, the one-command front door of ``hillclimb investigate``.
_DOORS: tuple[tuple[tuple[str, ...], Callable[[argparse._SubParsersAction], None]], ...] = (
    (("tc-verify",), _door(".tc_verify", "register_cli")),
    (("country",), _door(".country_door", "add_country_parser")),
    (("version",), _add_version_parser),
    (("examples",), _door(".examples_door", "add_examples_parser")),
    (("verify-dycore", "verify-mpas"), _add_verify_parsers),
    (("doctor",), _door(".doctor", "add_doctor_parser")),
    (("bench",), _door(".bench_report", "add_bench_parser")),
    (("mesh-plan",), _door(".mesh_plan_door", "add_mesh_plan_parser")),
    (("zoom",), _door(".mesh_plan_door", "add_zoom_parser")),
    (("noaa-mesh",), _door(".preset_prepare", "add_noaa_mesh_parser")),
    (("mesh-check",), _add_mesh_check_parser),
    (("mesh-rotate",), _door(".mesh_rotate_door", "add_mesh_rotate_parser")),
    (("oracle-gate",), _add_oracle_gate_parser),
    (("cull",), _door(".cull_door", "add_cull_parser")),
    (("intermediate",), _door(".hrrr_intermediate", "add_intermediate_parser")),
    (("init",), _door(".init_door", "add_init_parser")),
    (("surface-update",), _door(".init_door", "add_surface_update_parser")),
    (("init-source",), _door(".init_sources", "add_init_source_parser")),
    (("surface-series",), _door(".surface_series", "add_surface_series_parser")),
    (("lbc",), _door(".hrrr_intermediate", "add_lbc_parser")),
    (("lbc-wait",), _door(".lbc_stream", "add_lbc_wait_parser")),
    (("forecast",), _door(".forecast_door", "add_forecast_parser")),
    (("resume",), _door(".forecast_resume", "add_resume_parser")),
    (("moving",), _door(".moving_door", "add_moving_parser")),
    (("score",), _door(".observation_scorecard", "add_score_parser")),
    (("moving-ensemble", "ensemble"), _door(".ensemble", "add_ensemble_parser")),
    (("ensemble-prepare",), _door(".ensemble_prepare", "add_ensemble_prepare_parser")),
    (("recentre",), _door(".recentre", "add_recentre_parser")),
    (("pair",), _door(".pair_door", "add_pair_parser")),
    (("swath",), _door(".swath.door", "add_swath_parser")),
    (("cycle",), _door(".cycle.door", "add_cycle_parser")),
    (("physics",), _door(".physics_door", "add_physics_parser")),
    (("physics-resources",), _door(".mpasphys.resources_build", "add_physics_resources_parser")),
    (("fetch-assets",), _door(".assets", "add_fetch_assets_parser")),
    (("render",), _add_render_parser),
    (("products",), _door(".products_door", "add_products_parser")),
    (("redraw", "tiles", "globe", "globe-check", "store"), _door(".store_record", "add_store_parsers")),
    (("sounding", "soundings"), _door(".sounding_door", "add_sounding_parser")),
    (("levels",), _door(".store_levels", "add_levels_parser")),
    (("globe-store",), _door(".globe_store", "add_globe_store_parser")),
    (("export",), _door(".export_door", "add_export_parser")),
    (("add-nest",), _door(".add_nest_door", "add_add_nest_parser")),
    (("global",), _door(".global_door", "add_global_parser")),
    (("s2s",), _door(".s2s_door", "add_s2s_parser")),
    (("run-plan",), _door(".global_door", "add_run_plan_parser")),
    (("sources",), _door(".global_door", "add_sources_parser")),
    (("chem-sources",), _door(".chem_emissions", "add_parser")),
    (("global-cycle",), _door(".global_cycle", "add_global_cycle_parser")),
    (("regional",), _door(".regional_door", "add_regional_parser")),
    (("tangent", "adjoint-test", "sensitivity", "param-grad"), _door(".ad_doors", "add_ad_parsers")),
    (("hillclimb",), _door(".hillclimb.door", "add_hillclimb_parser")),
    (("ask",), _door(".hillclimb.investigate", "add_ask_parser")),
)


#: What a door that imports the engine while its parser is built says when the engine is absent. THE BREAKAGE
#: THIS PREVENTS (hex 0.4.10 gate, HXCI packaging job, 2026-10-29): the doors that take --output-format import
#: woof.output_formats as their parsers are built, so ``woof hex --help`` in an install without the engine
#: (the public CI packaging job installs the wheel with --no-deps) died with ModuleNotFoundError instead of
#: listing the doors.
#: The specifier comes from woof.hex.engine_pin (standard library only), so the floor is stated once: the 3.0.9
#: literal written here stayed behind when 0.7.4 moved the floor to 3.0.10.
def _engine_missing_text() -> str:
    # (Recast WOOF) the engine and woof hex ship together in recast-woof, so the remedy names it without a version
    return ("needs the woof engine, which is not installed: pip install --force-reinstall 'recast-woof' "
            "(the engine and woof hex ship together in recast-woof)")


ENGINE_MISSING = _engine_missing_text()


#: Commands that answer beside any woof: what is installed, and the files a first run reads.
BESIDE_ANY_ENGINE = frozenset({"doctor", "fetch-assets", "physics-resources", "sources", "examples"})


def _engine_too_old(argv: Sequence[str]) -> str | None:
    """What a command says beside a woof older than this release's minimum, or None.

    THE BREAKAGE THIS PREVENTS (0.7.15): pip brings the minimum with woof hex, but a later ``pip install recast-woof``
    puts an older engine back and only warns. The default globe then runs partly in binary64 and without the engine halves
    of this release's fixes, and nothing on the screen says so."""
    word = _command_word(argv)
    if word is None or word in BESIDE_ANY_ENGINE or {"--help", "-h", "--help-all"} & set(argv):
        return None
    from woof.hex.engine_pin import gpuwm_floor, older_than_minimum, update_command
    installed = older_than_minimum()
    if installed is None:
        return None
    return (f"this release needs woof {gpuwm_floor()} or later, and woof {installed} is installed. {word} was not started. "
            f"To update it: {update_command()}")


def _engine_missing(error: BaseException) -> bool:
    name = getattr(error, "name", None) or ""
    return name == "woof" or name.startswith("woof.")


def _needs_engine(arguments: argparse.Namespace) -> int:
    print(f"woof hex: the {arguments.command} door {ENGINE_MISSING}", file=sys.stderr)
    return 2


def build_parser(command: str | None = None) -> argparse.ArgumentParser:
    """The ``woof hex`` parser: every door, or only the door that registers ``command``.

    A door's parser is the same either way (same adder, same ``--numerics``),
    so ``build_parser(command).parse_args(argv)`` equals
    ``build_parser().parse_args(argv)`` for any ``argv`` naming ``command``.
    An unknown ``command`` builds every door, so argparse's refusal still
    lists every choice.
    """

    rows = _DOORS
    if command is not None:
        rows = tuple(row for row in _DOORS if command in row[0]) or _DOORS
    parser = argparse.ArgumentParser(
        prog="woof hex",
        description=(
            "woof hex: WOOF-HEX-A (hexagonal mesh; A for Atmosphere, as in MPAS-A), front doors for the "
            "GPU-native global variable-resolution model core (a port of MPAS-Atmosphere v8.4.2)"
        ),
    )
    parser.add_argument("--version", action="version", version=version_line(),
                        help="print the installed version and exit (the `version` door adds where it is installed)")
    parser.add_argument("--backend", choices=("cuda", "amd"),
                        help="execution backend (default: CUDA; AMD is experimental)")
    commands = parser.add_subparsers(dest="command", required=True)
    for names, add in rows:
        try:
            add(commands)
        except ModuleNotFoundError as error:
            # Listing every door (``--help``, an unknown word) keeps a door whose parser needs the engine,
            # as a stub that refuses by name; a door built alone refuses the same way in main().
            if rows is not _DOORS or not _engine_missing(error):
                raise
            for name in names:
                if name not in commands.choices:
                    stub = commands.add_parser(name, help=f"(not available here: this door {ENGINE_MISSING})")
                    stub.set_defaults(handler=_needs_engine)
    if rows is not _DOORS and command not in commands.choices:
        return build_parser()
    _add_numerics_option(commands)
    _whole_option_names(commands)
    from .option_help import fill
    fill(parser)        # words for the options whose door gave none
    if rows is _DOORS:
        _leave_out_of_the_list(parser, commands)
    return parser


def _unlisted() -> dict[str, str]:
    """The commands ``--help`` names in one line at its end instead of its list, each with why. They run as before.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): the list offered ``oracle-gate``, which stops without a source
    checkout, and ``ask``, which plans three kinds of question and turns the others down, beside the commands that do
    their work in every install."""

    out = {"ask": "experimental: three kinds of question so far"}
    if __getattr__("DEFAULT_ORACLE") is None:
        out["oracle-gate"] = "needs a source checkout"
    return out


def _leave_out_of_the_list(parser: argparse.ArgumentParser, commands: argparse._SubParsersAction) -> None:
    hidden = {name: why for name, why in _unlisted().items() if name in commands.choices}
    if not hidden:
        return
    commands._choices_actions = [row for row in commands._choices_actions if row.dest not in hidden]
    commands.metavar = "{" + ",".join(name for name in commands.choices if name not in hidden) + "}"
    parser.epilog = "Not in the list: " + "; ".join(f"{name} ({why})" for name, why in hidden.items()) + "."


def _whole_option_names(commands: argparse._SubParsersAction) -> None:
    """No command takes a shortened option name.  THE BREAKAGE THIS PREVENTS (0.7.13): ``--physics-suit=hrrrv5`` was
    read as ``--physics-suite`` by one parser and as nothing by the code that fills in the default suite, so one letter
    short of the name ran the default suite's forecast."""
    for sub in commands.choices.values():
        sub.allow_abbrev = False
        for action in sub._actions:
            if isinstance(action, argparse._SubParsersAction):
                _whole_option_names(action)


def _parse(parser: argparse.ArgumentParser, argv: Sequence[str]) -> argparse.Namespace:
    """``parse_args`` that names the closest option for a word the command does not have."""
    arguments, unknown = parser.parse_known_args(argv)
    if unknown:
        from difflib import get_close_matches
        commands = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
        known = commands.choices[arguments.command]._option_string_actions
        near = [match for word in unknown if word.startswith("--")
                for match in get_close_matches(word.split("=", 1)[0], known, n=1, cutoff=0.75)]
        parser.error(f"unrecognized arguments: {' '.join(unknown)}"
                     + (f". Did you mean {', '.join(near)}?" if near else ""))
    return arguments


def _print_help(argv: Sequence[str]) -> list[str]:
    """Print the page ``argv`` asks for and stop, or name the command meant by a misspelt one; else ``argv`` for argparse
    (``--help-all`` as its ``--help``, which prints every option)."""
    from . import help_pages
    word = _command_word(argv)
    if not argv or argv[0] in ("--help", "-h"):
        from importlib.util import find_spec
        note = None if find_spec("woof") is not None else f"Most commands need the woof engine. woof hex {ENGINE_MISSING}."
        print(help_pages.front_page(_unlisted(), note), end="")
        raise SystemExit(0 if argv else 2)
    names = [name for row in _DOORS for name in row[0]]
    if word is not None and word not in names:
        from difflib import get_close_matches
        near = get_close_matches(word, names, n=1, cutoff=0.6)
        print(f"woof hex: there is no command {word!r}." + (f" Did you mean {near[0]}?" if near else "")
              + " woof hex --help lists the commands.", file=sys.stderr)
        raise SystemExit(2)
    if word in help_pages.EVERYDAY_OPTIONS and {"--help", "-h"} & set(argv):
        try:
            parser = build_parser(word)
        except ModuleNotFoundError as error:
            if not _engine_missing(error):
                raise
            return list(argv)
        commands = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
        print(help_pages.command_page(word, commands.choices[word]), end="")
        raise SystemExit(0)
    return ["--help" if token == "--help-all" else token for token in argv]


def _command_word(argv: Sequence[str]) -> str | None:
    """The door an argument vector names (its first word), or None for ``--help`` and the like."""

    return str(argv[0]) if argv and not str(argv[0]).startswith("-") else None


#: Flags whose value is a signed coordinate list (LAT,LON[,...] or a S,N,W,E box).
COORDINATE_FLAGS = frozenset({"--point", "--requested-point", "--ellipse", "--blend-core", "--at", "--box"})


def join_negative_coordinates(argv: Sequence[str]) -> list[str]:
    """``--point -33.87,151.21`` as ``--point=-33.87,151.21``.

    argparse reads a token that starts with ``-`` as an option unless it matches its negative-number pattern
    (``^-\\d+$|^-\\d*\\.\\d+$``), which a comma-separated pair never does.  Only a coordinate flag followed by a
    token made wholly of comma-separated numbers is joined, so ``--point --help`` still errors as it should.

    THE BREAKAGE THIS PREVENTS (found 2026-11-15 beside the gpuwm 3.0.3 first-contact fixes; WOOF-ArWen's door joins
    these the same way): ``woof hex regional --point -33.9,151.2`` (Sydney), or any point south of the equator,
    stopped at ``argument --point: expected one argument``.
    """

    def numeric(token: str) -> bool:
        fields = token.split(",")
        if not token.startswith("-") or not 1 <= len(fields) <= 5:
            return False
        try:
            [float(field) for field in fields]
        except ValueError:
            return False
        return True

    argv = [str(token) for token in argv]
    joined: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in COORDINATE_FLAGS and index + 1 < len(argv) and numeric(argv[index + 1]):
            joined.append(f"{token}={argv[index + 1]}")
            index += 2
            continue
        joined.append(token)
        index += 1
    return joined


NUMERICS_HELP = (
    "kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and "
    "square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise "
    "proofs measured it and is the opt-in for byte-identity to native MPAS-A. Same key as the namelist's "
    "config_numerics and the WOOF_HEX_NUMERICS environment variable")


def _add_numerics_option(commands: argparse._SubParsersAction) -> None:
    """``--numerics {fast,strict}`` on every door (strict is opt-in)."""
    for sub in commands.choices.values():
        if any("--numerics" in action.option_strings for action in sub._actions):
            continue
        sub.add_argument("--numerics", choices=("fast", "strict"), default=None, help=NUMERICS_HELP)
    from .switches import FAST_COMMANDS, add_fast_option
    for name in FAST_COMMANDS:
        if name in commands.choices:
            add_fast_option(commands.choices[name])
    from . import noaa_settings
    for name in noaa_settings.COMMANDS:
        if name in commands.choices:
            noaa_settings.add_option(commands.choices[name])


def _select_numerics(arguments: argparse.Namespace) -> None:
    """Fix the process's numerics before any kernel compiles; ranks and subprocesses inherit it."""
    from . import numerics
    text = None
    path = getattr(arguments, "physics_namelist", None)
    if path is not None:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = None
    chosen, source = numerics.resolve(getattr(arguments, "numerics", None), text)
    numerics.set_mode(chosen, source=source)
    arguments.numerics = chosen
    arguments.numerics_source = source


#: The map credit variable the render door reads (woof.hex.start_credit.SOURCE_CREDIT_ENV).
SOURCE_CREDIT_ENV = "WOOF_HEX_SOURCE_CREDIT"


def _credit_start_source(arguments: argparse.Namespace) -> None:
    """Every map of a run started from a row whose licence asks for a credit carries it, when the host names none.

    THE BREAKAGE THIS PREVENTS (WN2 on hex, 18 Dec 2026): WeatherNext 2's weights are CC BY 4.0 and its start is
    ECMWF open data, both of which ask for a credit on every map; the maps of a hex zoom globe started from it said
    "source: Hex forecast" alone."""
    name = getattr(arguments, "source", None)
    if isinstance(name, str) and name.strip():
        from .start_credit import credit_start
        credit_start(name, getattr(arguments, "cycle", None))


def _fold_stochastic_switches(arguments: argparse.Namespace) -> None:
    """``--sppt/--no-sppt`` and ``--skeb/--no-skeb`` override the same keys of ``--stochastic`` JSON."""
    switches = {name: getattr(arguments, name) for name in ("sppt", "skeb")
                if getattr(arguments, name, None) is not None}
    if not switches or not hasattr(arguments, "stochastic"):
        return
    import json
    try:
        current = json.loads(arguments.stochastic) if arguments.stochastic else {}
    except json.JSONDecodeError as error:
        from .forecast_door import stochastic_json_refusal
        raise ValueError(stochastic_json_refusal(arguments.stochastic, error)) from None
    if not isinstance(current, dict):
        raise ValueError("--stochastic must be a JSON object")
    current.update(switches)
    arguments.stochastic = json.dumps(current, sort_keys=True)


def _streams_write_any_text() -> None:
    """Let an output stream that is not UTF-8 write every character the doors print.

    THE BREAKAGE THIS PREVENTS (0.6.2's check, Windows 11, Python 3.13): with its output piped or sent to a file,
    Python on Windows writes in the ANSI code page (cp1252), and ten doors' ``--help`` (forecast, global, regional,
    country, mesh-plan, pair, products, s2s, run-plan, global-cycle) stopped with ``UnicodeEncodeError`` on the arrow
    in their help text, exit 1, before printing it. Such a stream now writes a character it cannot encode as a
    backslash escape; a UTF-8 stream is left as it is.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if encoding.startswith("utf8") or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, OSError, ValueError):
            pass


def main(argv: Sequence[str] | None = None) -> int:
    _streams_write_any_text()
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "--version":
        # Answered here, before the engine is imported or any door's parser is built: the word a user types to
        # learn what is installed works in an install whose engine is missing or broken. It used to print the
        # usage line and exit 2.
        print(version_line())
        return 0
    too_old = _engine_too_old(argv)
    if too_old:
        print(f"woof hex: {too_old}", file=sys.stderr)
        return 2
    # GPUWM_FWD_SPEED=1 is the one switch for the fastest supported configuration: the engine's binary32 GFS v17
    # column words it covers are set here, before any door reads them, so every process the run starts has them
    # (woof.hex.turbo_controls.FWD_SPEED_ENGINE_WORDS; a word the user set is kept).
    from .switches import apply_fast_option, say_unread
    from .turbo_controls import apply_fwd_speed_engine_words
    if apply_fast_option(argv) == "on" and any(
            word.endswith("--numerics=strict") or (word.endswith("--numerics") and following.endswith("strict"))
            for word, following in zip(argv, [*argv[1:], ""])):
        print("woof hex: --fast on and --numerics strict ask for two configurations; strict takes no fast part. "
              "Leave one of them out.", file=sys.stderr)
        return 2
    from . import noaa_settings
    try:
        argv = noaa_settings.apply(_command_word(argv), argv)
    except noaa_settings.NoaaSettingsRefusal as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    say_unread()
    apply_fwd_speed_engine_words(argv=argv)
    try:
        from woof.backend import consume_backend_option
        argv = consume_backend_option(argv, local_backend_commands=("verify-dycore",))
    except ValueError as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as error:
        if not _engine_missing(error):
            raise
    if _command_word(argv) != "forecast":
        return _main_once(argv)
    # A storm-following segment in a resident moving process (woof.hex.mpasphys.moving_resident_v842): a stop that
    # handed its carrier over in memory continues here with the next segment's own argv, in this process.
    try:
        from .mpasphys import moving_resident_v842 as resident
    except ModuleNotFoundError as error:
        if not _engine_missing(error):
            raise
        return _main_once(argv)     # the forecast door refuses by name without the engine
    resident.begin_segment()
    rc = _main_once(argv)
    while rc == 0:
        following = resident.next_segment()
        if following is None:
            break
        try:
            rc = _main_once(following)
        except BaseException:
            resident.seal_handed("the continued segment raised")
            raise
        if rc != 0:
            resident.seal_handed(f"the continued segment returned {rc}")
    return rc


@contextlib.contextmanager
def _named_geography(arguments: argparse.Namespace):
    """``--geog DIR`` holds for every step of the command: each step that finds the geography itself (a forecast's drag
    statistics, a moved mesh's) reads woof's GPUWM_WPS_GEOG first.

    THE BREAKAGE THIS PREVENTS (0.7.13 and earlier): only the steps handed the folder read it. A zoom globe on gfs_v17
    ordered with --geog on a machine without woof's own copy built its mesh, static and start, then stopped at the forecast
    on "no geography root"."""
    import os
    from pathlib import Path
    geog = getattr(arguments, "geog", None)
    if not geog:
        yield
        return
    before = os.environ.get("GPUWM_WPS_GEOG")
    os.environ["GPUWM_WPS_GEOG"] = str(Path(geog).expanduser().absolute())
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("GPUWM_WPS_GEOG", None)
        else:
            os.environ["GPUWM_WPS_GEOG"] = before


def _main_once(argv: Sequence[str]) -> int:
    argv = _print_help(join_negative_coordinates(argv))
    try:
        parser = build_parser(_command_word(argv))
    except ModuleNotFoundError as error:
        if not _engine_missing(error):
            raise
        print(f"woof hex: the {_command_word(argv)} door {ENGINE_MISSING} ({error})", file=sys.stderr)
        return 2
    # Another command's word for the folder, the place, the spacing or the analysis is this command's too.
    from .option_spellings import own_words
    argv = own_words(parser, argv)
    arguments = _parse(parser, argv)
    arguments._argv = [str(item) for item in argv]
    from .forecast_resume import record_door
    record_door(argv, arguments)
    try:
        if hasattr(arguments, "output_format"):
            from woof.output_formats import options, require_binary
            for row in options(arguments)[0]:
                if row["writer"]:
                    require_binary(row)
        _fold_stochastic_switches(arguments)
        _select_numerics(arguments)
        _credit_start_source(arguments)
        with _named_geography(arguments):
            if arguments.command in {"init", "lbc"}:
                from .time_ledger import stage

                with stage(f"prep.{arguments.command}"):
                    return int(arguments.handler(arguments))
            return int(arguments.handler(arguments))
    except (MpasPortError, OSError, ValueError) as error:
        from .forecast_resume import goes_on
        if goes_on():
            return 1        # the forecast has said that it goes back and on; this attempt's own end is not the run's
        print(f"woof hex: {error}", file=sys.stderr)
        # A forecast that went unstable has failed; every other error here refused the request (forecast_stop).
        code = int(getattr(error, "exit_code", 2))
        if code == 2 and isinstance(error, MpasPortError):
            _write_refusal(error)
        return code


#: A composing door (global) names a file here for each stage it runs; a stage that refuses by name
#: (MpasPortError) writes its words to it, so the composing door records the stage as refused, not failed.
REFUSAL_FILE_ENV = "WOOF_HEX_REFUSAL_FILE"


def _write_refusal(error: BaseException) -> None:
    import os
    target = os.environ.get(REFUSAL_FILE_ENV)
    if not target:
        return
    try:
        from pathlib import Path
        Path(target).write_text(str(error) + "\n", encoding="utf-8")
    except OSError as failure:
        print(f"woof hex: could not write the refusal to {target}: {failure}", file=sys.stderr)


#: Door commands that hold the device.  Composing doors (global, regional, country) run these in a child
#: process so the CUDA context and every pooled byte end with the stage.  THE BREAKAGE THIS PREVENTS
#: (rolling 2.9.4 run, hex global-60km 24 h, 2026-10-21): the in-process forecast kept 11.6 GB of the card
#: through products, export and observation fetches for scoring, more than 10 min at 0 % GPU, so no other
#: job could admit on the card.  The stages after it are host work (Rust renderer, NetCDF export, scorer).
DEVICE_COMMANDS = frozenset({"forecast", "recentre"})


def run_stage(argv: Sequence[str], env: dict[str, str] | None = None) -> int:
    """Run one door command for a composing door: device commands in a child process, the rest in-process."""

    argv = [str(item) for item in argv]
    if argv and argv[0] in DEVICE_COMMANDS:
        import os
        from woof.parent_death import child_environment
        from .run_stop import run_child
        # The stage ends with this command, however this command ends. THE BREAKAGE THIS PREVENTS (24 Dec 2026): a
        # plain `kill` of `woof hex global` ended the door alone; its forecast went on without it and held the card.
        # SIGTERM reaches the forecast's own stop (stop_signal), so its history is closed at a step boundary.
        child = {**os.environ, **(env or {}), **child_environment()}
        return run_child([sys.executable, "-m", "woof.hex.cli", *argv], env=child)
    return int(main(argv))


def run_exit_handlers() -> None:
    """What the interpreter runs at a normal exit, in its order, without the module teardown after it.

    threading's exit hooks first (``threading._shutdown``: concurrent.futures stops its process pools and
    the kernel plans' compile pools drop their workers), then the ``atexit`` functions. THE BREAKAGE THIS
    PREVENTS (the hl-3 headline run, 2026-10-24): running ``atexit`` alone skipped the threading hooks, so
    multiprocessing's exit function joined an idle spawn compile worker that nothing had told to stop, and a
    finished forecast (receipt and products written) never exited.
    """
    import atexit
    import threading
    try:
        shutdown = getattr(threading, "_shutdown", None)
        if shutdown is not None:
            shutdown()
    finally:
        atexit._run_exitfuncs()


def device_process_exit(code: int) -> None:
    """End a device-command process without the interpreter's module teardown.

    THE BREAKAGE THIS PREVENTS (HEX-PHYSICS-PARITY run group 2 #6): a moving segment on the MPAS suite route
    finished, wrote its receipt ("completed": true) and its carrier, then died with SIGSEGV (rc -11) while the
    interpreter tore modules down: cupy's ``Event.__del__`` ran after the CUDA context was gone
    ("cudaErrorDeviceUninitialized: invalid device context").  The controller counted the finished segment as
    failed and launched a recovery.  Here the exit handlers run exactly as at a normal exit (kernel-cache and
    prewarm manifests, history writers), the streams are flushed, and the process ends with the door's code
    before any late finalizer can touch the device (the forked member slot in woof.hex.forecast_batch does the
    same).
    """
    import atexit
    import os
    try:
        run_exit_handlers()
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(int(code))


def entry() -> int:
    """The console door: :func:`main`, with a device command's process ended by :func:`device_process_exit`."""
    argv = sys.argv[1:]
    if sys.platform == "win32":
        from .windows_host import utf8_entry

        code = utf8_entry(argv)
        if code is not None:
            return code
    try:
        code = main(argv)
    except SystemExit as error:
        if not argv or argv[0] != "forecast" or not isinstance(error.code, int):
            raise
        code = error.code
    except KeyboardInterrupt:
        print(f"\nwoof hex: {_command_word(argv) or 'the command'} stopped by Ctrl-C", file=sys.stderr, flush=True)
        code = 130
    if argv and argv[0] in DEVICE_COMMANDS:
        go_on()
        device_process_exit(code)
    return code


def go_on() -> None:
    """A forecast that goes back to a checkpoint after an unstable step, or back to its own step past it, goes on in a
    new image of this process (woof.hex.forecast_resume): the card is free of the run before it, and the process that
    holds the card, its number and its place in a queue stay the same."""
    import os
    from .forecast_resume import next_command
    command = next_command()
    if command is None:
        return
    try:
        run_exit_handlers()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, "-m", "woof.hex.cli", *command])


if __name__ == "__main__":
    raise SystemExit(entry())

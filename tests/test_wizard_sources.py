"""``woof domain --source`` is the source registry, not a hand-held list.

The 2026-08-17 model battery ran ten init sources end to end and found the
wizard door open for three of them: ``woof domain --source`` accepted
``{gfs, hrrr, era5}``, so every other battery TOML was hand-assembled from a
``--root-dx 3`` emission with the boundary cadence typed in by a person.  A
source with a runnable profile and no way to plan a domain for it is
engine-proven, not shipped.

These tests bind the closure, and they are deliberately written so that not
one of them names a model in an assertion about mechanism:

* every registered runnable source plans, and its emitted ``namelist.wps``
  carries the cadence its REGISTRY ROW declares;
* a regional source refuses an out-of-coverage plan AT PLAN TIME, naming the
  corner, the source index it maps to and the window -- the ICON-EU failure
  the battery could only get out of a preparation traceback;
* a row nobody has written code for still plans (the arbitrary acceptance
  test: a synthetic registry row goes through the whole door);
* a registered row with no runnable route refuses by name rather than by
  argparse's "invalid choice".
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from source_parameter_examples import source_parameter_args
from route_fixture_windows import route_cycle, route_hours, route_start

from woof.cli import main as cli_main
from woof import source_adapters as registry
from woof.source_adapters import (AdapterStatus, LambertGridWindow,
                                   RegularLatLonWindow, get_source_adapter,
                                   source_coverage_window,
                                   source_forcing_interval_seconds,
                                   wizard_planable_source_ids)
from woof.source_authorities import packaged_authorities
from woof.source_coverage import window_centre

#: A point every global source reaches, in the middle of the certified
#: CONUS envelope so the regional rows that also cover it plan there too.
_GLOBAL_POINT = (38.5, -97.5)


def _plan_point(source: str) -> tuple[float, float]:
    """A point inside SOURCE's own coverage, taken from its registry row.

    Table-driven on purpose: a per-source point table in a test is the same
    per-model bandaid the registry exists to abolish, and it would pass
    while the door stayed shut for a model nobody remembered to list.
    """

    centre = window_centre(source_coverage_window(source))
    return _GLOBAL_POINT if centre is None else centre


_PLAN_CYCLE = "2026-08-17T00"


def _plan_cycle(source: str) -> str:
    """A cycle inside SOURCE's own published period, from its fetch contract.

    Table-driven like _plan_point.  Since 5ecd0d4a9 a native CF source
    (20crv3-cf) is fetched from an archive that ends in 2015, and the plan
    door checks the window against it, so a 2026 cycle is refused there
    for a reason that is not the one under test.
    """

    from datetime import datetime, timedelta

    from woof import fetch_routes
    from woof.fetch import native_cf_fetch_contract

    if source in fetch_routes.route_ids():
        # A table route's own publication period (the GEFS v11 archives end
        # in 2020; the 0.1 degree IFS opens on 2026-10-20).
        return f"{route_cycle(source, 0):%Y-%m-%dT%H}"
    try:
        contract = native_cf_fetch_contract(source)
    except (KeyError, ValueError):
        contract = None
    if contract is None:
        return _PLAN_CYCLE
    from woof.cf_archive_fetch import row
    end = datetime.fromisoformat(row(get_source_adapter(source).source_id)[
        "coverage_end"])
    return f"{(end - timedelta(days=1)):%Y-%m-%dT00}"


def _emit(tmp_path: Path, source: str, *extra: str,
          point: tuple[float, float] | None = None,
          cycle: str | None = None, hours: str = "6",
          extra_card: str = "16gb") -> tuple[int, Path]:
    cycle = _plan_cycle(source) if cycle is None else cycle
    lat, lon = point if point is not None else _plan_point(source)
    out = tmp_path / f"{source.replace('-', '_')}.toml"
    # These are geometry/acquisition tests. Explicitly accept the selected
    # row's terms for planning only; default licence refusals are tested in
    # test_earth2_licensing.py and no weight bytes are fetched here.
    try:
        row = get_source_adapter(source).model_row or {}
    except ValueError:
        row = {}
    licence_args = []
    if row and row.get("licence_class") != "permissive":
        licence_args = ["--accept-licence", (row.get("weights") or {}).get("licence", "unresolved weight licence")]
    rc = cli_main([
        "domain", f"--point={lat:.4f},{lon:.4f}", "--card", extra_card,
        # The row's own spelling: a model's plain name (rap) is read at this
        # door as its finest grid for the date (tests/test_plain_source_names.py).
        "--root-dx", "3", "--hours", hours, "--source", registry.written_source_name(source),
        "--cycle", cycle, "--out", str(out), *licence_args,
        *source_parameter_args(source), *_start_args(source), *extra])
    return rc, out


def _start_args(source: str) -> tuple[str, ...]:
    """--forecast-start-hour for a route that publishes no f000 (the GEFS
    reforecast starts at f003), read from its row; none otherwise."""

    from woof import fetch_routes

    if source not in fetch_routes.route_ids() or not route_start(source):
        return ()
    return ("--forecast-start-hour", str(route_start(source)))


# ---------------------------------------------------------------------------
# The door: every registered runnable source plans.
# ---------------------------------------------------------------------------

def _sources_with_public_bytes() -> frozenset[str]:
    """Every source `woof fetch` can download, read from the AUTHORITY.

    Deliberately not ``woof.fetch.fetch_front_door_sources()``: that is
    the seam under test here, and a test that asks the seam what the seam
    should say passes while the door is shut.  The two things a fetch can
    run are a row in the packaged acquisition-route document and one of
    the hand-written transports that predate it, so this reads the JSON
    itself and adds the named legacy list.  The 2026-08-17 defect this
    pins: ten routes were open and the hint seam still spelled four
    models by hand, so `woof domain` printed "stage the bytes yourself"
    for every model whose route had just landed.
    """

    from woof.fetch_routes import LEGACY_ROUTE_SOURCES, ROUTE_TABLE_NAME

    table = json.loads(
        (Path(registry.__file__).with_name("authorities") / ROUTE_TABLE_NAME)
        .read_text(encoding="utf-8"))
    return (frozenset(table["routes"]) | frozenset(LEGACY_ROUTE_SOURCES)
            | frozenset(row.source_id for row in registry.source_adapters()
                        if row.acquisition_owner))


def _routed_sources() -> frozenset[str]:
    """The table-driven half, read from the authority document."""

    from woof.fetch_routes import ROUTE_TABLE_NAME

    table = json.loads(
        (Path(registry.__file__).with_name("authorities") / ROUTE_TABLE_NAME)
        .read_text(encoding="utf-8"))
    return frozenset(table["routes"])


_ROUTED_SOURCES = _routed_sources()


def _local_input_source_ids() -> frozenset[str]:
    """Rows prepared from bytes a person stages, read from the AUTHORITIES.

    The second half of what a ``[fetch]`` table may describe: a source
    with no download route still carries the acquisition metadata that
    says WHICH staged bytes (source, cycle, cadence), and review asks for
    the input root on top of it.  Deliberately not
    ``runplan.drivability_for``: that verdict is the seam the emission is
    being checked against, and a test that asks the implementation what
    the implementation should say passes while both are wrong together.
    The three facts are read where they are declared -- the registry row,
    the preparation-runner table, and the packaged profile's own
    composition state.
    """

    from woof.source_authorities import packaged_profile
    from woof.source_cli import preparation_runners

    runners = preparation_runners()
    staged = []
    for source in wizard_planable_source_ids():
        adapter = get_source_adapter(source)
        runner = runners.get(adapter.runner)
        if not (adapter.runnable and runner and runner.local_kind
                and adapter.packaged_profile):
            continue
        if packaged_profile(
                adapter.packaged_profile)["composition_state"] == "composed":
            staged.append(source)
    return frozenset(staged)


def _refused_source_ids() -> frozenset[str]:
    """The runnable rows the route authority refuses by name."""

    from woof.fetch_routes import ROUTE_TABLE_NAME

    table = json.loads(
        (Path(registry.__file__).with_name("authorities") / ROUTE_TABLE_NAME)
        .read_text(encoding="utf-8"))
    return frozenset(table["refusals"])


def _planable_sources_with_public_bytes() -> list[str]:
    """The fetchable sources the wizard plans.

    86dfe06f0 added a route whose registry row the wizard does not plan
    (rrfs-ens, explicit_composition_required): a fetch-only source.  Its
    own cell below asserts the wizard refuses it by name.
    """

    return sorted(_sources_with_public_bytes() & set(wizard_planable_source_ids()))


@pytest.mark.parametrize(
    "source", sorted(_sources_with_public_bytes() - set(wizard_planable_source_ids())))
def test_a_fetch_only_source_is_refused_by_the_wizard_naming_its_state(
        tmp_path, capsys, source):
    """A route can download what no preparation can start from yet; the
    wizard says so by the registry row's state instead of writing a
    configuration nothing could prepare."""

    # The row's own state, whichever it is: rrfs-ens was the first such
    # route (explicit_composition_required); the analysis-only surface
    # donors (ncep-r1-seaice, gefs-reforecast-land) are
    # adapter_mapping_required, and the wizard names that state as well.
    status = get_source_adapter(source).status
    assert status in (AdapterStatus.COMPOSITION_REQUIRED,
                      AdapterStatus.MAPPING_REQUIRED), status
    rc, out = _emit(tmp_path / source, source)
    err = capsys.readouterr().err
    assert rc == 2 and not out.exists(), err
    assert status.value in err, err


@pytest.mark.parametrize("source", _planable_sources_with_public_bytes())
def test_routed_source_prints_a_runnable_fetch_next_step(
        tmp_path, capsys, source):
    """Automatic routes print go; separate acquisition routes retain fetch."""
    import shlex
    from woof.cli import build_parser
    from woof.runplan import PlanError, prepared_chain_for_source

    rc, out = _emit(tmp_path / source, source)
    assert rc == 0
    printed = capsys.readouterr().out
    config = tomllib.loads(out.read_text(encoding="utf-8"))
    try:
        prepared_chain_for_source(source)
        automatic = "case_data" not in config
    except PlanError:
        automatic = False
    if automatic:
        line = next(line.strip() for line in printed.split("next:")[-1].splitlines()
                    if line.strip().startswith("woof go "))
        args = build_parser().parse_args(shlex.split(line)[1:])
        assert args.config.resolve() == out.resolve()
        assert args.data_dir is None  # Same managed downloads as the terminal.
        assert not args.dry_run
        assert f"{line} --dry-run" in printed
    else:
        assert f"woof fetch --source {registry.written_source_name(source)} " in printed
    assert "has no download route" not in printed, printed
    assert config["fetch"]["source"] == source


@pytest.mark.parametrize(
    "source", sorted(_ROUTED_SOURCES & set(wizard_planable_source_ids())))
def test_printed_fetch_step_plans_through_the_real_planner(
        tmp_path, capsys, source):
    """Step 1 is RUN, not read: its argv goes through the real planner.

    ``fetch_routes.resolve_request`` decides everything a fetch will do
    before a byte moves, so planning the printed command proves the step
    exits 0 rather than 2.  The defect class: the wizard printed
    ``--area`` at every source, and a table route publishes whole objects
    with no subsetting service in front of them, so the emitted recipe's
    first line was refused for every model with a route.
    """

    import shlex

    from woof.fetch import parse_cycle
    from woof import fetch_routes

    # The ordinary next step is now one woof go command. The explicit
    # explanation retains the individual fetch recipe for scripted workflows.
    rc, _ = _emit(tmp_path / source, source, "--explain")
    assert rc == 0
    line = next(l for l in capsys.readouterr().out.splitlines()
                if "woof fetch --source " in l)
    argv = shlex.split(line.strip(), posix=False)
    flags = {argv[i]: argv[i + 1] for i in range(len(argv) - 1)
             if argv[i].startswith("--")}
    fetch_routes.resolve_request(
        source, cycle=parse_cycle(flags["--cycle"], source),
        hours=int(flags["--hours"]),
        cadence=(int(flags["--cadence"]) if "--cadence" in flags else None),
        start_hour=int(flags.get("--forecast-start-hour", 0)),
        host=None, member=None,
        source_parameters=flags.get("--source-parameters"),
        area=flags.get("--area"), out=Path(flags["--out"]))


def _printed_fetch_arguments(printed):
    """Read executable fetch lines, including unnumbered supplement commands."""
    import re
    import shlex

    commands = []
    for line in printed.split("next:", 1)[1].splitlines():
        match = re.fullmatch(r"(?:\d+\.\s+)?(woof\s+fetch\b.*)", line.strip())
        if match:
            commands.append(shlex.split(match[1], comments=True)[1:])
    return commands


class RemoteAcquisitionReached(Exception):
    pass


def _stop_at_remote_acquisition(monkeypatch):
    from woof import fetch as acquisition, era5_acquisition, era5_arco

    def remote_boundary(*args, **kwargs):
        raise RemoteAcquisitionReached

    monkeypatch.setattr(acquisition, "require_published_cycle", remote_boundary)
    monkeypatch.setattr(era5_acquisition, "_client", remote_boundary)
    monkeypatch.setattr(era5_arco, "retrieve_era5_arco", remote_boundary)
    from woof import earth2_run
    monkeypatch.setattr(earth2_run, "run_model", remote_boundary)
    # The annual CF archives (20crv3-cf, fetchable since 5ecd0d4a9) reach
    # their publisher through cf_archive_fetch's own transport, not the
    # cycle-publication probe; without this the cell fetched from PSL.
    from woof import cf_archive_fetch
    monkeypatch.setattr(cf_archive_fetch, "_download", remote_boundary)


def test_printed_fetch_arguments_include_indented_supplements():
    printed = '''woof fetch --out ignored
next:
  1. woof fetch --out "primary inputs"
     # Stage the local inputs, then acquire their supplement:
     woof fetch --retrieve --out "supplement inputs"
     # woof fetch --out commented
  2. woof check config.toml
'''
    assert _printed_fetch_arguments(printed) == [
        ["fetch", "--out", "primary inputs"],
        ["fetch", "--retrieve", "--out", "supplement inputs"],
    ]


@pytest.mark.parametrize("source", wizard_planable_source_ids())
def test_printed_chain_parses_with_matching_acquisition(
        tmp_path, capsys, monkeypatch, source):
    """Every printed fetch reaches transport, including local-source supplements."""
    import shlex
    from woof.cli import build_parser
    from woof.source_adapters import default_edge_interval_seconds

    _stop_at_remote_acquisition(monkeypatch)

    rc, out = _emit(tmp_path / "command paths", source, "--explain")
    assert rc == 0
    printed = capsys.readouterr().out
    # The complete chain owns the config checks formerly repeated by three
    # per-source emissions and a regional in-window emission.
    from woof.domain_wizard import experiment_from_text

    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    config = tomllib.loads(text)
    assert config["experiment"]["run_seconds"] == 21600.0
    assert experiment_from_text(text, source=str(out)).run_seconds == 21600.0
    namelists = sorted(out.parent.glob("*.namelist.wps"))
    assert namelists, f"{source} emitted no namelist.wps"
    # The spacing the printed fetch takes: hourly where the source is published hourly.
    declared = int(default_edge_interval_seconds(source, start_hour=0, hours=6)
                   or source_forcing_interval_seconds(source))
    assert f" interval_seconds = {declared},\n" in namelists[0].read_text(encoding="utf-8")
    expected_fetch = (source in _sources_with_public_bytes()
                      or source in _local_input_source_ids())
    assert ("fetch" in config) is expected_fetch, source
    if not expected_fetch:
        assert "NO [fetch] TABLE" in text
    for argv in _printed_fetch_arguments(printed):
        with pytest.raises(RemoteAcquisitionReached):
            cli_main(argv)
    if source not in _sources_with_public_bytes():
        return

    commands = {}
    for line in printed.split("next:")[-1].splitlines():
        line = line.strip()
        if len(line) > 3 and line[:3] in ("1. ", "2. ", "3. "):
            argv = shlex.split(line[3:], comments=True)
            assert argv[0] == "woof"
            commands[argv[1]] = build_parser().parse_args(argv[1:])
    fetch = commands["fetch"]
    assert fetch.source == config["fetch"]["source"]
    row = get_source_adapter(source).model_row or {}
    if row and row.get("licence_class") != "permissive":
        licence = (row.get("weights") or {}).get("licence", "unresolved weight licence")
        assert fetch.accept_licence == [licence]
        if "go" in commands:
            assert commands["go"].accept_licence == [licence]
    # [fetch].out is relative to the config, the printed --out to the cwd (D-11).
    assert fetch.out.resolve() == (out.parent / config["fetch"]["out"]).resolve()
    assert commands["check"].config.resolve() == out.resolve()
    launch = commands.get("go", commands.get("run"))
    assert launch.config.resolve() == out.resolve()
    if "go" in commands:
        assert launch.data_dir.resolve() == fetch.out.resolve()
    else:
        from woof.fetch import era5_combined_name
        forcing = out.parent / config["case_data"]["forcing"][0]
        assert forcing.resolve() == (
            fetch.out / era5_combined_name(fetch.era5_provider)).resolve()


_TEMPLATE_SOURCES = tuple(source for source in wizard_planable_source_ids()
                          if get_source_adapter(source).fetch_requires_retrieve)


@pytest.mark.parametrize("source", _TEMPLATE_SOURCES)
@pytest.mark.parametrize("explain", [False, True])
def test_template_source_retrieves_by_default(tmp_path, capsys, monkeypatch, source, explain):
    from woof.runplan import _fetch_arguments_from_hints

    _stop_at_remote_acquisition(monkeypatch)
    rc, out = _emit(tmp_path / "command paths", source,
                    *(["--explain"] if explain else []))
    assert rc == 0
    commands = _printed_fetch_arguments(capsys.readouterr().out)
    config = tomllib.loads(out.read_text(encoding="utf-8"))
    assert config["fetch"]["retrieve"] is True
    # Automatic launches consume the same hints without printing a separate fetch.
    if not commands:
        commands = [["fetch", *_fetch_arguments_from_hints(
            config["fetch"], out=out.parent / config["fetch"]["out"])]]
    for argv in commands:
        assert "--retrieve" in argv
        with pytest.raises(RemoteAcquisitionReached):
            cli_main(argv)


@pytest.mark.parametrize("explain", [False, True])
@pytest.mark.parametrize("source", [source for source in _TEMPLATE_SOURCES if source == "era5"])
@pytest.mark.parametrize("selection,transport", [
    (["--era5-provider", "cds"], "cds"),
    (["--era5-provider", "arco"], "arco"),
    (["--era5-product", "ensemble_members", "--member", "3"], "cds"),
])
def test_printed_reanalysis_fetch_retrieves_by_default(
        tmp_path, capsys, monkeypatch, source, explain, selection, transport):
    """Execute the printed CLI through dispatch, stopping at the remote transfer."""
    import shlex
    from woof import era5_acquisition, era5_arco

    calls = []
    monkeypatch.setattr(era5_acquisition, "retrieve_era5",
                        lambda **kwargs: calls.append(("cds", kwargs)))
    monkeypatch.setattr(era5_arco, "retrieve_era5_arco",
                        lambda **kwargs: calls.append(("arco", kwargs)))
    rc, out = _emit(tmp_path / "command paths", source, *selection,
                    *(["--explain"] if explain else []))
    assert rc == 0
    line = next(line.strip()[3:] for line in capsys.readouterr().out.splitlines()
                if line.strip().startswith("1. woof fetch "))
    assert cli_main(shlex.split(line)[1:]) == 0
    assert len(calls) == 1, "printed fetch wrote a template instead of retrieving inputs"
    assert calls[0][0] == transport
    config = tomllib.loads(out.read_text(encoding="utf-8"))
    assert config["fetch"]["retrieve"] is True
    assert calls[0][1]["out"].resolve() == (out.parent / config["fetch"]["out"]).resolve()
    assert calls[0][1]["hours"] == config["fetch"]["hours"]
    assert calls[0][1]["cadence"] == config["fetch"]["cadence"]
    assert calls[0][1].get("member") == config["fetch"].get("member")


@pytest.mark.parametrize("source", sorted(_sources_with_public_bytes()))
def test_hand_written_fetch_table_validates_for_every_routed_source(source):
    """A hand-written ``[fetch]`` table naming a routed source loads.

    The validator and the emitter read one definition of "can be
    fetched", so a table typed by hand for any downloadable source is
    accepted rather than refused as an unknown source.
    """

    from woof import fetch_routes
    from woof.fetch import validate_fetch_hints

    table = {"source": source, "cycle": "2026-08-17T00", "hours": 6, "out": "data"}
    if source in fetch_routes.route_ids():
        # Each route asked about a window it publishes: its own period,
        # its first lead, and one time for an analysis-only donor.
        table.update(cycle=f"{route_cycle(source, 0):%Y-%m-%dT%H}",
                     hours=route_hours(source, 6))
        if route_start(source):
            table["forecast_start_hour"] = route_start(source)
        from source_parameter_examples import source_parameters_value
        if source_parameters_value(source) is not None:
            table["source_parameters"] = source_parameters_value(source)
    validate_fetch_hints(table, source="hand-written.toml")


# ---------------------------------------------------------------------------
# Regional coverage: refused at plan time, with the breakage named.
# ---------------------------------------------------------------------------

def _regional_sources() -> tuple[str, ...]:
    return tuple(s for s in wizard_planable_source_ids()
                 if source_coverage_window(s) is not None)


@pytest.mark.parametrize("source", _regional_sources())
def test_regional_source_refuses_out_of_coverage_at_plan_time(
        tmp_path, capsys, source):
    """Half a world east of the grid centre, at the same latitude.

    Same hemisphere, same projection family, so what refuses is coverage
    and nothing else: every shipped regional window spans well under 180
    degrees of longitude, so this point is outside all of them.
    """

    lat, lon = _plan_point(source)
    opposite = (lat, ((lon + 180.0 + 180.0) % 360.0) - 180.0)
    rc, out = _emit(tmp_path / source, source, point=opposite)
    err = capsys.readouterr().err
    assert rc == 2, err
    assert not out.exists(), "a refused plan must write nothing"
    assert "Traceback" not in err
    assert source in err or source.upper() in err
    if "look swapped" in err:
        # RDPS reaches over the pole, so this point read the other way round
        # (83 N 56 E) is inside its grid, and the refusal says that instead.
        assert "is outside" in err and source == "gem-rdps", err
        return
    # The substance the battery's preparation-stage message got right and
    # the wizard could not say at all: where the target lands in the
    # SOURCE's own index space, and what the source covers.  HRRR's
    # certified route says it in its own words (it knows about the
    # interpolation halo as well as the rectangle); every other regional
    # source says it in the generic window's words.  Both name indices.
    assert any(token in err for token in ("source index", "i=", "j=")), err
    assert "choose a source" in err, err


#: What the 2026-08-17 battery's ICON-EU PREPARATION printed, on real
#: bytes, after decoding 1,752 objects and 73 seconds of work:
#:
#:   target point (0, 0) at lat/lon (34.2972, -102.4465) maps to source
#:   index x=-1263.144 y=76.756, and the source covers x=0..1376
#:   (lon -23.5..62.5) y=0..656 (lat 29.5..70.5)
#:
#: The wizard now answers the same question from the registry before
#: anything is downloaded, so the two answers have to agree.
#:
#: That product (DWD's regular lat-lon ICON-EU) is retired: since
#: 9aa9e87b51 ICON-EU arrives on its native grid and is normalized onto a
#: 0.0625 degree grid whose window is x=0..1405 (lon -24.625..63.1875)
#: y=0..725 (lat 25.5625..70.875).  The measured corner is the target's,
#: so it is re-indexed on that grid: x=-1245.144 y=139.756.
_BATTERY_ICON_EU_PREP_CORNER = (-102.4465, 34.2972)
_ICON_EU_NORMALIZED_ORIGIN, _ICON_EU_STEP_DEG = (-24.625, 25.5625), 0.0625
_BATTERY_ICON_EU_PREP_INDEX = tuple(
    (corner - origin) / _ICON_EU_STEP_DEG
    for corner, origin in zip(_BATTERY_ICON_EU_PREP_CORNER,
                              _ICON_EU_NORMALIZED_ORIGIN))
_BATTERY_DOMAIN = dict(point=(38.5, -97.5), nx=300, ny=300, dx_m=3000.0)


def test_plan_time_refusal_agrees_with_the_measured_preparation_refusal():
    """Same corner, same source index, from table data instead of bytes."""

    import re

    from woof.domain_wizard import (_projection_entries,
                                     source_coverage_refusal)

    lat, lon = _BATTERY_DOMAIN["point"]
    message = source_coverage_refusal(
        _projection_entries(lat, lon, "auto"),
        _BATTERY_DOMAIN["nx"], _BATTERY_DOMAIN["ny"],
        source="icon-eu", root_dx_m=_BATTERY_DOMAIN["dx_m"])
    assert message is not None
    found = re.search(r"x=(-?\d+\.\d+) y=(-?\d+\.\d+)", message)
    assert found, message
    planned = (float(found.group(1)), float(found.group(2)))
    # ICON-EU's grid step is 0.0625 deg; the preparation reports the
    # target's own corner and the wizard the root's corner mass point, so
    # they are one half-cell apart by construction and no further.
    for planned_value, measured in zip(planned, _BATTERY_ICON_EU_PREP_INDEX):
        assert abs(planned_value - measured) < 1.0, message
    # And the window itself is quoted exactly as the preparation quoted it.
    assert "x=0..1405" in message and "y=0..725" in message


def test_a_domain_near_a_regional_edge_warns_instead_of_refusing(
        tmp_path, capsys):
    """Warn where the MARGIN overruns; refuse only where the DOMAIN does.

    A fitted root inside the grid whose margined forcing box runs off the
    north edge is a legal plan -- for a coverage-boxed source ``--area``
    is a coverage check, not a crop -- so the box is clamped into the
    grid and the clamp is disclosed.  This path existed for HRRR alone;
    every regional row reaches it now.
    """

    rc, out = _emit(tmp_path, "rrfs", point=(51.0, -100.0), extra_card="24gb")
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert out.is_file()
    assert "clamped" in captured.err
    assert "RRFS coverage ends there" in captured.err


def test_out_of_coverage_refusal_names_the_offending_corner(tmp_path, capsys):
    """The measured battery case, at plan time instead of at prep time.

    ICON-EU over the battery's central-US domain: the run cost a full
    acquisition and 73 s of preparation to learn the grid does not reach
    the target.  Same answer, before anything is downloaded.
    """

    rc, out = _emit(tmp_path, "icon-eu", point=(38.5, -97.5))
    err = capsys.readouterr().err
    assert rc == 2
    assert not out.exists()
    assert "icon-eu" in err
    # The normalized grid's window (9aa9e87b51), as the preparation quotes it.
    assert "25.5625" in err and "70.875" in err and "-24.625" in err
    assert "63.1875" in err


# ---------------------------------------------------------------------------
# The arbitrary acceptance test: a row nobody wrote code for.
# ---------------------------------------------------------------------------

def _install_row(monkeypatch, adapter) -> None:
    adapters = registry._ADAPTERS + (adapter,)
    aliases = dict(registry._ALIASES)
    for name in (adapter.source_id, *adapter.aliases):
        aliases[name.strip().lower().replace("_", "-")] = adapter
    monkeypatch.setattr(registry, "_ADAPTERS", adapters)
    monkeypatch.setattr(registry, "_ALIASES", aliases)


def _synthetic(source_id: str, **overrides):
    fields = dict(
        source_id=source_id, aliases=(), upstream_model_id=None,
        source_kind=registry.SourceKind.DETERMINISTIC_STATE,
        file_family="GRIB2", decoder="packaged profile + GRIB2 bridges",
        default_product="pres", required_products=("pres",),
        max_forecast_hour=48,
        upstream_ingest="declarative_mapping_v1_over_packaged_profile",
        status=AdapterStatus.RUNNABLE_NOT_CERTIFIED,
        field_mapping="probe", level_mapping="probe",
        cadence_mapping="probe", stock_wrf_gate="probe",
        runnable=True, runner="mapped_composition_v1",
        forcing_interval_seconds=7200.0,
        notes="synthetic registry row used to prove zero code per model",
    )
    fields.update(overrides)
    return registry.SourceAdapter(**fields)


def test_a_new_registry_row_plans_with_no_new_code(tmp_path, monkeypatch):
    """Adding a model must be a ROW.  This adds one and uses the door."""

    _install_row(monkeypatch, _synthetic("probe-global"))
    rc, out = _emit(tmp_path, "probe-global", point=_GLOBAL_POINT)
    assert rc == 0
    namelist = out.parent / f"{out.stem}.namelist.wps"
    # The cadence the ROW declared, in the emitted namelist, with nothing
    # in woof/domain_wizard.py knowing this source exists.
    assert " interval_seconds = 7200,\n" in namelist.read_text(
        encoding="utf-8")


def test_a_new_regional_row_refuses_out_of_its_declared_window(
        tmp_path, monkeypatch, capsys):
    window = RegularLatLonWindow(south=-40.0, west=110.0,
                                 north=-10.0, east=155.0, nx=721, ny=481)
    _install_row(monkeypatch,
                 _synthetic("probe-regional", coverage_window=window))
    inside = window_centre(window)
    rc, out = _emit(tmp_path / "in", "probe-regional", point=inside)
    assert rc == 0, capsys.readouterr().err
    rc, out = _emit(tmp_path / "out", "probe-regional",
                    point=_GLOBAL_POINT)
    err = capsys.readouterr().err
    assert rc == 2
    assert not out.exists()
    assert "probe-regional" in err and "110" in err and "155" in err


def test_a_row_with_no_cadence_refuses_by_naming_the_missing_fact(
        tmp_path, monkeypatch, capsys):
    _install_row(monkeypatch,
                 _synthetic("probe-cadenceless",
                            forcing_interval_seconds=None))
    rc, out = _emit(tmp_path, "probe-cadenceless", point=_GLOBAL_POINT)
    err = capsys.readouterr().err
    assert rc == 2
    assert not out.exists()
    assert "cadence" in err


# ---------------------------------------------------------------------------
# Registered but not plannable: refused by name, never by "invalid choice".
# ---------------------------------------------------------------------------

def _unplannable() -> tuple[str, ...]:
    plannable = set(wizard_planable_source_ids())
    return tuple(a.source_id for a in registry.source_adapters()
                 if a.source_id not in plannable)


@pytest.mark.parametrize("source", _unplannable())
def test_registered_but_unrunnable_source_refuses_by_name(
        tmp_path, capsys, source):
    rc, out = _emit(tmp_path, source, point=_GLOBAL_POINT)
    err = capsys.readouterr().err
    assert rc == 2
    assert not out.exists()
    assert source in err
    assert "invalid choice" not in err
    assert "Traceback" not in err
    # A refusal stands only if it names the breakage: the reader is told
    # what is missing and which sources DO plan.
    assert any(word in err for word in ("no runnable", "cadence"))


def test_unknown_source_lists_the_registry(tmp_path, capsys):
    rc, out = _emit(tmp_path, "not-a-model", point=_GLOBAL_POINT)
    err = capsys.readouterr().err
    assert rc == 2
    assert not out.exists()
    assert "not-a-model" in err
    assert "gfs" in err and "era5" in err


def test_registry_alias_resolves_to_its_row(tmp_path):
    """`--source gem` was measured refusing while every doc said "gem"."""

    assert get_source_adapter("gem").source_id == "gem-gdps"
    rc, out = _emit(tmp_path, "gem", point=_GLOBAL_POINT)
    assert rc == 0
    config = tomllib.loads(out.read_text(encoding="utf-8"))
    assert config["experiment"]["name"]


# ---------------------------------------------------------------------------
# The declared facts are the SAME facts the decode route reads.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "source", [a.source_id for a in registry.source_adapters()
               if a.packaged_profile and a.forcing_interval_seconds])
def test_declared_cadence_matches_the_packaged_mapping(source):
    """The registry's spacing is the one every door writes by default, so
    the decode must take it.  It is the packaged mapping's declared
    spacing, or (A173) a whole multiple of it that the mapping takes and
    the source's route row names as its default: the mapping declares the
    finest spacing the publisher posts, the row what a window that names
    no cadence takes."""

    from woof import fetch_routes
    from woof.source_authorities import boundary_interval_refusal

    adapter = get_source_adapter(source)
    mapping = json.loads(
        packaged_authorities(adapter.packaged_profile)["mapping"]
        .read_text(encoding="utf-8"))
    target = mapping["target"]
    if float(target["boundary_interval_seconds"]) == adapter.forcing_interval_seconds:
        return
    assert boundary_interval_refusal(
        target, int(adapter.forcing_interval_seconds)) is None, (
        f"{source}: the packaged mapping refuses the registry row's own "
        "boundary cadence")
    # A parameterized model declares its own output spacing; several model
    # rows share a decoder whose minimum spacing is finer than theirs.
    if adapter.model_table:
        if adapter.model_row:
            assert float(adapter.model_row["step_hours"]) * 3600 == adapter.forcing_interval_seconds
        return
    route = fetch_routes.table_route(source)
    assert (route is not None and route.default_cadence * 3600
            == adapter.forcing_interval_seconds), (
        f"{source}: the registry row and the packaged mapping disagree "
        "about the source's own boundary cadence, and no route row names "
        "the registry's as its default")


def test_declared_conus_window_reproduces_the_native_grid_envelope():
    """The declared window is the grid, not a hand-held box.

    The retired CONUS box disagreed with the real grid by degrees; this
    binds the declaration to the computation the certified HRRR route
    already performs from the grid definition itself.
    """

    from woof.ingest.hrrr_target import hrrr_coverage_envelope

    window = source_coverage_window("hrrr")
    assert isinstance(window, LambertGridWindow)
    assert window.envelope() == hrrr_coverage_envelope()
    # RRFS's post writes the grid HRRR's header names, on the header's sphere;
    # HRRR's own cells are on WRF's 6,370 km sphere.
    from dataclasses import replace
    assert window.earth_radius_m == 6370000.0
    assert source_coverage_window("rrfs") == replace(window, earth_radius_m=6371229.0)


def test_fetch_and_wizard_read_one_coverage_definition():
    from woof.fetch import source_coverage_envelope

    for source in wizard_planable_source_ids():
        window = source_coverage_window(source)
        expected = None if window is None else window.envelope()
        assert source_coverage_envelope(source) == expected, source


# ---------------------------------------------------------------------------
# The published page has to agree with the doors.
#
# docs/public/SOURCES.md said "`woof fetch` downloads gfs, gdas, hrrr and
# era5" while docs/public/DATA.md published a working command for ten more.
# A reader who believes the first page hand-stages bytes they could have
# downloaded, so the contradiction is a defect in the product, not a typo.
# ---------------------------------------------------------------------------

def _sources_page() -> str:
    from pathlib import Path as _Path

    import woof

    return (_Path(woof.__file__).parent.parent
            / "docs" / "public" / "SOURCES.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("source", sorted(_sources_with_public_bytes()))
def test_the_sources_page_lists_every_source_the_fetch_door_serves(source):
    assert f"`{source}`" in _sources_page(), source


def test_the_sources_page_does_not_deny_a_route_that_exists():
    """No sentence claiming the fetch door reaches only the legacy four."""

    from woof.fetch_routes import LEGACY_ROUTE_SOURCES

    page = _sources_page()
    legacy = ", ".join(f"`{name}`" for name in LEGACY_ROUTE_SOURCES[:-1])
    denial = f"downloads {legacy} and `{LEGACY_ROUTE_SOURCES[-1]}`"
    assert denial not in page, denial


@pytest.mark.parametrize("source", sorted(_refused_source_ids()))
def test_the_sources_page_names_every_refused_source(source):
    """The three runnable rows with no route are named, not omitted."""

    assert f"`{source}`" in _sources_page(), source

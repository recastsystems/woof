"""What a fresh install is told about the geography, the tables a run stages itself, the sounding store
and woof hex.

THE BREAKAGE THIS PREVENTS
--------------------------
* ``woof doctor`` before ``woof fetch-geog`` said ``0 of them blocking (exit 0)`` while a plain
  ``woof go`` could not start without the geography.
* ``woof domain`` (``warning:``) and ``woof doctor`` (``MISSING``) flagged the aerosol-aware
  Thompson suite's two tables, which the first run fetches itself.
* With no sounding renderer (a site with no network), ``woof go`` said nothing and the run folder
  had no column store and no record of why: the runner's line did not start with ``warning:`` or
  ``note:``, the only lines ``woof go`` shows of a passing stage.
* The README pinned ``woof hex==0.7.2`` long after it was current, and its plain extra, in the
  README's CUDA 13 environment, swaps the toolkit for CUDA 12 and adds a second CuPy.
"""
from __future__ import annotations

import inspect
import re
import types
from pathlib import Path

import pytest

from woof import doctor

REPO = Path(__file__).resolve().parents[1]


# --- geography -----------------------------------------------------------------------------------

def test_an_unfetched_geography_tree_is_an_option_and_not_a_failure(tmp_path):
    # Breakage it prevents (3.0.19): the README's first two commands, install and doctor, ended in exit 1 on a
    # good install.  Since 3.0.20 a forecast fetches the land data under its own domains (woof.geog_area), so
    # the whole tree is not a step before the first forecast: the report says READY and names the command.
    checks = doctor._geog_tree_checks(tmp_path / "WPS_GEOG")
    assert len(checks) == 1
    check = checks[0]
    assert check.status == "missing" and check.severity == doctor.SEVERITY_OPT_IN
    assert check.action == "woof fetch-geog"
    assert doctor.blocking_gaps(checks) == [] and doctor.next_steps(checks) == []
    brief = doctor.format_brief([doctor.Check("python", "verified", "3.12"), check]).splitlines()
    assert brief[0].startswith("woof doctor: READY")
    assert any(line.strip().startswith("MISSING WPS_GEOG") and line.endswith("-> woof fetch-geog")
               for line in brief)


def test_a_partial_tree_is_not_the_unfetched_one(tmp_path):
    tree = tmp_path / "WPS_GEOG"
    tree.mkdir()
    checks = [c for c in doctor._geog_tree_checks(tree, consumers=("wrf",)) if c.status == "missing"]
    assert checks and all(c.blocking for c in checks)
    assert not any(doctor.unfetched_geography(c) for c in checks)


@pytest.mark.parametrize("held", [("regional",), ("static_sources",), ("regional", "static_sources")])
def test_the_first_forecast_leaves_the_computer_ready(tmp_path, held):
    # Breakage it prevents (3.0.20 before release): the tiles woof go fetches for its own domains, and HRRR's land
    # data, lie under the same root, so after the first forecast doctor found "9 of 9 dataset(s) absent", said NOT
    # READY, exited 1 and asked for the whole world, while the next forecast ran.
    tree = tmp_path / "WPS_GEOG"
    for name in held:
        (tree / name / "topo_gmted2010_30s").mkdir(parents=True)
    checks = doctor._geog_tree_checks(tree)
    assert [check.name for check in checks] == ["WPS_GEOG"]
    assert doctor.blocking_gaps(checks) == [] and checks[0].action == "woof fetch-geog"
    assert "holds only the tiles of forecasts made here" in checks[0].detail
    # One dataset of the world tree beside them is a download that stopped: still a gap that blocks.
    (tree / "albedo_modis").mkdir()
    assert doctor.blocking_gaps(doctor._geog_tree_checks(tree, consumers=("wrf",)))


def test_setup_without_geography_does_not_fail_on_the_tree_it_skipped(monkeypatch, capsys):
    from woof import setup_cli

    geog = doctor.Check("WPS_GEOG", "missing", "/x does not exist (the default geog_root)",
                        action="woof fetch-geog", brief="/x does not exist",
                        severity=doctor.SEVERITY_NEXT_STEP, blocking=False)
    other = doctor.Check("bridge x", "missing", "not staged", action="woof fetch-bridges",
                         brief="not staged")
    found = {"checks": [doctor.Check("python", "verified", "3.12"), geog]}
    monkeypatch.setattr(doctor, "collect_checks", lambda: list(found["checks"]))
    # Every staging step succeeds without running: only the estate verdict decides.
    monkeypatch.setattr(setup_cli, "_run_step", lambda module_name, overrides: (0, ""))

    args = types.SimpleNamespace(with_geog=False, with_earth2=False, explain=False, from_dir=None)
    assert setup_cli.setup_main(args) == 0
    assert "not staged -- WPS_GEOG" in capsys.readouterr().out
    found["checks"].append(other)
    assert setup_cli.setup_main(args) == 1
    # Asked for the geography and still without it: the gap is the command's.
    found["checks"].remove(other)
    args.with_geog = True
    assert setup_cli.setup_main(args) == 1


# --- the tables the first run stages ------------------------------------------------------------

def test_the_inspect_only_answer_is_a_note_when_the_run_stages_the_tables(monkeypatch, capsys):
    from woof import table_assets
    from woof.core import preflight

    def staged_by_run(**_):
        raise table_assets.TablesStagedByFirstRun(
            "aerosol-aware Thompson needs qr_acr_qg_V4.dat, freezeH2O.dat, which are not staged at /t "
            "-- the first `woof go` run downloads and checks the two tables (about 315 MiB)")

    monkeypatch.setattr(table_assets, "require_thompson_tables", staged_by_run)

    class _Domain:
        run = types.SimpleNamespace(mp_physics=28)

    preflight._warn_unstaged_physics_tables(types.SimpleNamespace(domains=(_Domain(),)))
    err = capsys.readouterr().err
    assert err.startswith("note: ") and "warning" not in err.lower()
    assert "first `woof go` run downloads" in err


def test_the_first_run_answer_keeps_the_old_contract_and_is_caught_first():
    import inspect
    from woof import table_assets
    from woof.core import preflight

    # Every caller that caught the old refusal still catches it.
    assert issubclass(table_assets.TablesStagedByFirstRun, table_assets.MissingTableAssets)
    source = inspect.getsource(preflight._warn_unstaged_physics_tables)
    assert source.index("except TablesStagedByFirstRun") < source.index("except FileNotFoundError")


# --- the sounding store under `woof go` ---------------------------------------------------------

def test_no_renderer_is_a_warning_line_and_a_record_in_the_run_folder(tmp_path, capsys):
    from woof import prepared_single_domain_forecast as single

    class _Columns:
        def stop(self):
            return {"files": 0, "bytes": 0, "seconds": 0.0, "out": str(tmp_path / "columns"),
                    "failed": [], "missing": None,
                    "unavailable": "RendererUnavailable: rw_soundings could not be fetched (HTTP 404)"}

    summary = single._finish_owned_columns(_Columns())
    assert single._columns_exit(summary) == 0  # the forecast's result stands
    record = tmp_path / "columns" / single.UNAVAILABLE_RECORD
    assert "rw_soundings could not be fetched" in record.read_text(encoding="utf-8")
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if line.strip()]
    # Since dccc8f4d76 the warning that names what was not drawn is followed by
    # the command that draws it from the finished run, indented under it.
    assert lines and lines[0].startswith("warning: ")
    assert all(line.startswith(("warning: ", "  woof soundings ")) for line in lines), lines
    assert str(record) in err


def test_the_store_s_own_warnings_reach_gpuwm_go(tmp_path, monkeypatch, capsys):
    from woof import prepared_single_domain_forecast as single
    import woof.live_columns as live

    captured = {}

    class _Live:
        def __init__(self, out, warn=None, frames=None, **_):
            captured["warn"] = warn

    monkeypatch.setattr(live, "LiveColumns", _Live)
    monkeypatch.delenv("WOOF_COLUMNS", raising=False)
    single._route_owned_columns(outdir=tmp_path, observer=None)
    captured["warn"]("columns_unavailable", "no column store for this run: RendererUnavailable: x")
    line = capsys.readouterr().err.strip()
    # woof go shows a passing stage's `warning:` and `note:` lines and nothing else.
    assert line.lower().startswith("warning:") and "columns_unavailable" in line


# --- the README's woof hex line -----------------------------------------------------------------

@pytest.mark.skip(reason="Recast WOOF carries the hex model inside recast-woof; its README has no separate hex install line")
def test_the_readme_hex_line_names_a_floor_and_the_extra_for_each_cuda():
    text = (REPO / "README.md").read_text(encoding="utf-8")
    flat = " ".join(text.split())
    assert "woof hex==" not in flat, "a pinned hex version goes stale with the next hex release"
    assert re.search(r"woof hex \d+\.\d+\.\d+ or newer", flat)
    assert "`woof hex[gpu-cu13]` beside `all-cu13`" in flat
    assert "`woof hex[gpu-cu12]` beside `all-cu12`" in flat


@pytest.mark.skip(reason="(WOOF) both models are one install; the page names no separate hex release")
def test_the_pairing_page_names_the_readmes_hex_floor_and_no_other_release():
    """THE BREAKAGE (3.0.19): the page said "The woof hex release on PyPI is 0.3.3" and that installing it replaces this
    woof with 2.8.0, more than thirty hex releases after both had stopped being true."""
    floor = r"woof hex (\d+\.\d+\.\d+) or newer"
    readme = " ".join((REPO / "README.md").read_text(encoding="utf-8").split())
    page = " ".join((REPO / "docs/public/WITH-GPUWM-HEX.md").read_text(encoding="utf-8").split())
    assert re.findall(floor, page) == re.findall(floor, readme) != []
    assert set(re.findall(r"(?:woof hex|hex) v?(\d+\.\d+\.\d+)", page)) == set(re.findall(floor, page))
    assert "2.8." not in page and "woof hex==" not in page


@pytest.mark.skip(reason="(WOOF) the README opens with a forecast of its own; the doctor's first command is the engine's")
def test_ready_names_the_first_command_of_the_readme_s_first_forecast():
    """THE BREAKAGE: READY said ``next: woof go forecast.toml`` on a new machine, which has no such file."""

    from woof import doctor
    lines = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").splitlines()
    assert doctor.FIRST_FORECAST in lines
    assert lines[lines.index(doctor.FIRST_FORECAST) + 2] == "woof go forecast.toml"
    assert "FIRST_FORECAST" in inspect.getsource(doctor.verdict)

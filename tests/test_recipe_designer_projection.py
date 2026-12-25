"""The recipe designer projects a recipe's disk the way the engine does for the run the page starts.

Breakage these prevent: once the render choice became a required argument
of disk_budget.projected_run_bytes, the recipe designer still called it
without one, so every projection it makes (the disk figure of each recipe
row, the output intervals it picks per card, the words of each row's disk
basis) raised TypeError and no seed recipe could be designed or rebuilt.
No test called the designer, so the suite stayed green.  A designer that
answered the choice with "no pictures" would instead fit rows to a disk
budget the run then overruns, because the page starts every recipe with
the standard picture set.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof import disk_budget, runplan
from woof.first_products import DEFAULT_RENDER_PRODUCTS

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


@pytest.fixture
def design(tmp_path, monkeypatch):
    """tools/wiki_seed/design_recipes.py, with its work folder under tmp_path."""
    monkeypatch.setenv("RECIPE_WORK", str(tmp_path / "work"))
    # The designer puts its engine tree first on sys.path; keep that local.
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(
        "design_recipes_under_test", ROOT / "tools" / "wiki_seed" / "design_recipes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shipped_rows():
    for path in sorted((ROOT / "woof/gui/seed/recipes").glob("*.json")):
        for recipe in json.loads(path.read_text(encoding="utf-8"))["recipes"]:
            for row in recipe["cards"]:
                if row.get("fits"):
                    yield path.name, row


def _fit(row, restart_interval_s=0.0):
    """The part of a designer fit that the projection reads, rebuilt from a shipped row.

    The history is the writer's inventory for each grid's run settings (A190), so the
    fit carries the row's physics suite and each grid's spacing and cumulus switch.
    """
    return {"domains": [{"nx": d["nx"], "ny": d["ny"], "nz": d["nz"], "dx_km": d["dx_km"],
                         "cu_physics": d["cu_physics"], "parent_id": d.get("parent_id")}
                        for d in row["domains"]],
            "physics": row["physics"]["profile"],
            # The source's recipe settings change the history inventory (HRRR's alb_sol = 1).
            "source": row["source"],
            "restart_interval_s": restart_interval_s, "fetch": None, "chain": None}


def _priced_from_the_renderers_catalog(design):
    """The shipped rows were priced with the renderer's picture catalog (9e9bc2a0ec); without a usable
    rw_wrfbatch the projection prices pictures from the measured fallback table instead, so a row's saved
    total cannot match and the comparison would report a disk figure as wrong.  THE BREAKAGE THIS
    PREVENTS: on the public Windows cpu job (no renderer built) and on a box whose staged renderer failed
    its contract check, both tests below read 25.5 saved against 16.1 GiB computed for
    tc-2004086s29318 and named the recipe data, not the missing renderer."""
    try:
        design.require_renderer_catalog()
    except SystemExit as refusal:
        pytest.fail(f"needs the rw_wrfbatch renderer's picture catalog, which is not usable here: {refusal}")


def test_the_designer_projects_every_shipped_row_with_its_pictures(design):
    _priced_from_the_renderers_catalog(design)
    rows = list(_shipped_rows())
    assert rows
    for name, row in rows:
        out = row["output"]
        p = design.projection(_fit(row), float(row["length_h"]) * 3600,
                              out["history_interval_s"], out["nest_history_interval_s"])
        assert p["picture_bytes"] > 0, (name, row["card_gb"])
        # The row's own disk basis names the pictures and the history the
        # designer projected when the row was built.
        assert f"the rendered pictures, {p['picture_bytes'] / GIB:.1f} GiB" in row["disk_basis"], \
            (name, row["card_gb"])
        assert f"the history files, {p['history_bytes'] / GIB:.1f} GiB" in row["disk_basis"], \
            (name, row["card_gb"])


def test_recipe_figures_are_not_written_without_the_renderers_catalog(design, monkeypatch):
    """The 3.0.8 regeneration ran where no renderer was built: every row's pictures came from the
    measured fallback table, under half of what a page run draws, and both tests above went red only on
    a machine that had one."""
    from woof import runplan as plan_module
    monkeypatch.setattr(plan_module, "render_catalog", lambda: {"products": []})
    with pytest.raises(SystemExit, match="renderer's picture catalog"):
        design.require_renderer_catalog()
    monkeypatch.setattr(plan_module, "render_catalog",
                        lambda: {"local_run": {"products": [{"name": "t2m", "kind": "surface"}]}})
    design.require_renderer_catalog()


def _page_plan(route, run_dir):
    """The run-plan the page writes when a recipe row is pressed (woof/gui/api.py)."""
    if route == "experiment":
        # An ERA5 row and the storm-following layout: the page names the set.
        return SimpleNamespace(route="experiment", config_intent=None, run_dir=run_dir,
                               run_options={"render_products": DEFAULT_RENDER_PRODUCTS})
    return SimpleNamespace(route="prepared", config_intent={}, run_dir=run_dir, run_options={})


def test_saved_recipe_totals_match_the_current_picture_allowance(design):
    """The event-page disk check reads these totals before run-plan starts."""
    _priced_from_the_renderers_catalog(design)
    for name, row in _shipped_rows():
        out = row["output"]
        p = design.projection(_fit(row, restart_interval_s=3600), row["length_h"] * 3600,
                              out["history_interval_s"], out["nest_history_interval_s"])
        total = p["total_bytes"] + row["download"]["bytes"] + row["download"]["preparation_bytes"]
        # Both the saved total and its picture-only update round to 0.1 GiB.
        assert abs(row["disk_gib"] - total / GIB) <= 0.1, (name, row["card_gb"])
        assert total <= row["disk_budget_gib"] * GIB, (name, row["card_gb"])


@pytest.mark.parametrize("route", ["prepared", "experiment"])
def test_the_designer_and_the_engine_charge_the_same_pictures(design, tmp_path, route):
    plan = _page_plan(route, tmp_path)
    plan.run_options["keep_checkpoints"] = design.KEEP_CHECKPOINTS
    # The chain comes from the engine's resolve answer, as fit_domain reads it.
    fit = {"domains": [{"nx": 170, "ny": 170, "nz": 49, "dx_km": 3.0, "cu_physics": 0},
                       {"nx": 336, "ny": 336, "nz": 49, "dx_km": 1.0, "cu_physics": 0}],
           "physics": "thompson-mp8-ysu-mm5-noah-rte-rrtmgp-v1",
           "restart_interval_s": 3600.0, "fetch": None,
           "chain": runplan._preparation_chain(plan, {})}
    run_seconds, root_s, nest_s = 6 * 3600.0, 3600.0, 900.0
    designed = design.projection(fit, run_seconds, root_s, nest_s)
    exp = SimpleNamespace(run_seconds=run_seconds, restart_interval_s=3600.0, domains=[
        SimpleNamespace(grid_id=i + 1, history_interval_s=root_s if i == 0 else nest_s,
                        run=design.domain_run(fit, d, run_seconds))
        for i, d in enumerate(fit["domains"])])
    engine = runplan._disk_projection(plan, exp, raw={}, data=None, fetch_arguments=None)
    # Both draw the page's default set, the 36 standard maps since f592e31e34.
    assert designed["picture_bytes"] == engine["picture_bytes"] == sum(
        disk_budget.projected_picture_bytes(d.run.nx, d.run.ny, run_seconds,
                                           d.history_interval_s, DEFAULT_RENDER_PRODUCTS)
        for d in exp.domains)
    assert designed["total_bytes"] == engine["total_bytes"]


def test_the_designer_prices_each_grid_s_physics_and_refuses_a_bare_grid(design):
    """A190: a grid size alone priced a moist run's history as a dry one, under half of what it
    writes, so the designer fitted output intervals that overran the card's disk budget."""
    grid = {"nx": 552, "ny": 552, "nz": 49, "dx_km": 0.25, "cu_physics": 0}
    with pytest.raises(ValueError, match="names no physics suite"):
        design.projection({"domains": [grid], "restart_interval_s": 0.0, "fetch": None,
                           "chain": None}, 3600.0, 3600.0, 3600.0)
    run = design.domain_run({"physics": "thompson-mp8-ysu-mm5-noah-rte-rrtmgp-v1"}, grid, 3600.0)
    assert run.moist and run.mp_physics == 8 and run.cu_physics == 0
    with pytest.raises(TypeError, match="resolved RunConfig"):
        disk_budget.history_frame_bytes(SimpleNamespace(nx=552, ny=552, nz=49))
    # The measured 250 m child of tests/test_downscale_checkpoint_disk.py wrote 1.2 GB a frame
    # on this grid; the dry pricing said 0.50 GB.  Since the writer carries WRF's radiation
    # accumulations and COSZEN (integrate/2.9.1 07da44ca29a, forward-merged at 5c66532fadc,
    # 41 more surface words) the same frame priced 1.55 GB; since a default run leaves twelve
    # scheme-internal fields out of its history (041e9e3d93) it prices 1.40 GB.  A dry frame is
    # still under half.
    assert 1.35e9 < disk_budget.history_frame_bytes(run) < 1.45e9


def _calls_without_render(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name != "projected_run_bytes":
            continue
        keywords = {keyword.arg for keyword in node.keywords}
        if "render" not in keywords and None not in keywords:
            yield node.lineno


def test_every_caller_in_the_engine_and_its_tools_passes_the_render_choice():
    # A caller no test reaches only fails when someone runs it, as the
    # recipe designer did; this reads every call site instead.
    pattern = re.compile(r"\bprojected_run_bytes\s*\(")
    # Build output, vendored crates and the designer's scratch hold no caller.
    skip = {".git", "__pycache__", "node_modules", "target", "vendor", "work"}
    missing, callers = [], set()
    for folder in ("woof", "tools"):
        for directory, subdirs, files in os.walk(ROOT / folder):
            subdirs[:] = [name for name in subdirs if name not in skip]
            for file in files:
                if not file.endswith(".py"):
                    continue
                path = Path(directory) / file
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                if not pattern.search(text):
                    continue
                name = path.relative_to(ROOT).as_posix()
                callers.add(name)
                missing.extend(f"{name}:{line}" for line in _calls_without_render(path))
    # Recast WOOF leaves the wiki seed tools out (tests/_woof_left_out.txt: tools/wiki_seed/**); a caller the tree
    # does not carry is not expected here.
    from _woof_snapshot import left_out
    assert {name for name in ("woof/runplan.py", "tools/wiki_seed/design_recipes.py")
            if not left_out(name)} <= callers
    assert missing == []


def test_event_recipe_note_uses_the_local_run_catalog(design):
    from _woof_snapshot import engine_note

    note = engine_note("3.0.15")
    if note is None:
        pytest.skip("Recast WOOF's CHANGELOG links to the engine's notes, which hold the event recipes' entry")
    note = note.split("The event recipes", 1)[1].split("\n- ", 1)[0]
    # A particular history file can add its own generic two-dimensional rows.
    # The designer asks for the local run products before any such file exists.
    assert "local run" in note
    assert not re.search(r"\d+-map catalog", note)
    assert f"of {len(list(_shipped_rows()))} " in note
    # The catalog half needs a usable rw_wrfbatch. Where none is built (the public Windows cpu job), the two
    # pricing tests above already refuse by name (stage1_windows_known.txt lists them); this one checks the note
    # and stops there. THE BREAKAGE THIS PREVENTS: the 3.0.15 cut's emulated Windows cpu partition went red here.
    try:
        design.require_renderer_catalog()
    except SystemExit as refusal:
        pytest.skip(f"the note is checked; the catalog half needs the rw_wrfbatch renderer: {refusal}")
    catalog = runplan.render_catalog()
    assert catalog["local_run"]["products"]


def test_saved_domain_intents_write_at_the_intervals_used_for_disk():
    """Repricing a layout must change the plan as well as the storage estimate."""
    rows = [(name, row) for name, row in _shipped_rows() if row["door"] == "domain"]
    if not rows:
        from _woof_snapshot import left_out
        if left_out("woof/gui/seed/recipes"):
            pytest.skip("Recast WOOF leaves the event recipes out; this case runs in the engine's tree")
    assert rows
    differences = []
    for name, row in rows:
        intent = row["intent"]
        expected = {"history_interval_s": row["output"]["history_interval_s"]}
        if intent.get("chain"):
            expected["nest_history_interval_s"] = row["output"]["nest_history_interval_s"]
        requested = {k: intent[k] for k in ("history_interval_s", "nest_history_interval_s") if k in intent}
        if requested != expected:
            differences.append((name, row["card_gb"], requested, expected))
    assert not differences, differences

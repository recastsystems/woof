"""A run started from HRRR's native files takes the observed snow, as every other source's start does.

Colorado, 20 December 2026 12Z, 3 km, 52,790 land cells: HRRR's own snow water
averages 1.7 mm and SNODAS's 15.6.  The three places that solve the prepared
surface asked for no analysis, so the start kept the 1.7.
"""
import ast
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.ingest import hrrr_physics
from tools import hrrr_single_domain_benchmark as preparer

TOOL = Path(preparer.__file__)
START = datetime(2026, 12, 20, 12)


class _Asked(Exception):
    pass


def _asked(monkeypatch):
    seen = {}

    def resolve(met, cfg, static, **kwargs):
        seen.update(kwargs)
        raise _Asked
    monkeypatch.setattr(hrrr_physics, "resolve_prepared_noah_surface", resolve)
    return seen


def _posted_head(monkeypatch, grid):
    seen = _asked(monkeypatch)
    with pytest.raises(_Asked):
        preparer._write_posted_head(
            SimpleNamespace(), **_arguments(preparer._write_posted_head, dict(
                grid=grid, dc=SimpleNamespace(run=None), timing={}, source_forecast_hours=(0, 1),
                shared_source=SimpleNamespace(posted={"start_marker_sha256": {}}), reused_surface=None,
                initial_snapshot=SimpleNamespace(valid_time=START))))
    return seen


def _arguments(function, given):
    import inspect
    return {name: given.get(name) for name, p in inspect.signature(function).parameters.items() if name != "args"}


def test_the_prepared_surface_is_told_where_and_when_it_is(monkeypatch):
    grid = object()
    context = _posted_head(monkeypatch, grid)["land_state"]
    assert context.valid_time == START and context.grid is grid


def test_strict_mode_keeps_hrrrs_own_snow(monkeypatch):
    import woof.wrf_exact as wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    assert _posted_head(monkeypatch, object())["land_state"] is None


def test_every_preparing_call_passes_it():
    calls = [node for node in ast.walk(ast.parse(TOOL.read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "resolve_prepared_noah_surface"]
    assert len(calls) == 3
    for call in calls:
        assert "land_state" in {keyword.arg for keyword in call.keywords}, call.lineno

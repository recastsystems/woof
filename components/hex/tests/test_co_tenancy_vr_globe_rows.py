"""Co-tenancy rows for the 3 km r480 region and the 96-to-3 km zoom globe (ask E2c, 10 Dec 2026).

THE BREAKAGES THESE PREVENT:
- The table stopped at 30,120 cells on 59 levels, so a hrrrv5 region of about 120k cells and a zoom globe of 163,522
  cells took one member a card on any card. A mesh no row covers takes its card's count and the priced memory decides.
- A zoom globe has no kind of its own: the planner would price it as a quasi-uniform globe, and the forecast process's
  own roster admission (``multi_member.admit_suite_group``) reads "global" for any mesh without boundaries, so the two
  admissions could read different rows and disagree (the planner packs N, the runtime refuses and splits).
- ``admission_configuration`` priced every kind that is not "global" as a limited area, which a zoom globe is not.

CPU only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import device_admission, global_door, global_ensemble
from woof.hex.device_admission import (CO_TENANCY_ROWS, MESH_KIND_ENV, VR_GLOBE_MESH_KIND, CoTenancyRow,
                                      co_tenancy_limits, co_tenancy_table, roster_mesh_kind)

GIB = 1024**3
ZOOM_R400_CELLS = 163_522


REGION_R480_CELLS = 120_453


@pytest.mark.parametrize("kind, cells", [("point-cull", REGION_R480_CELLS), (VR_GLOBE_MESH_KIND, ZOOM_R400_CELLS)])
def test_memory_decides_at_a_size_no_row_was_measured_at(kind, cells):
    """THE BREAKAGE THIS PREVENTS: a 3 km region of 120,453 cells and a zoom globe of 163,522 were held to one member on
    any card, a 96 GB card included."""
    asked = dict(mesh_kind=kind, cells=cells, levels=59, suite="hrrrv5")
    assert [co_tenancy_table(**asked, card_bytes=size * GIB) for size in (12, 16, 31, 95)] == [1, 2, 3, 4]
    assert co_tenancy_table(**dict(asked, levels=80), card_bytes=95 * GIB) == 1     # no price measured at 80 levels
    # The priced memory holds a large member to fewer: 28 GiB each on 95 GiB free is three, 60 GiB each is one.
    held = dict(asked, card_bytes=95 * GIB, free_bytes=95 * GIB)
    assert min(co_tenancy_limits(**held, solo_required_bytes=28 * GIB)) == 3
    assert min(co_tenancy_limits(**held, solo_required_bytes=60 * GIB)) == 1


def test_a_row_with_a_suite_names_the_run_it_rests_on():
    for row in CO_TENANCY_ROWS:
        assert row.suite is None or "per member" in row.receipt and "MiB" in row.receipt, row


def test_the_table_is_read_by_kind_cells_levels_card_and_suite(monkeypatch):
    rows = (CoTenancyRow("vr-globe", 100_000, 59, 0, 1, receipt="run A"),
            CoTenancyRow("vr-globe", 100_000, 59, 30 * GIB, 2, receipt="run A, 1.13x per member, 28,026 MiB",
                         suite="convection_permitting"))
    monkeypatch.setattr(device_admission, "CO_TENANCY_ROWS", rows)
    table = dict(mesh_kind="vr-globe", cells=92_818, levels=59, card_bytes=31 * GIB)
    assert co_tenancy_table(**table, suite="convection_permitting") == 2
    assert co_tenancy_table(**table, suite="hrrrv5") == 1             # measured on another suite: not this one's
    assert co_tenancy_table(**table) == 1                             # no suite named: suite rows do not apply
    assert co_tenancy_table(**{**table, "card_bytes": 16 * GIB}, suite="convection_permitting") == 1
    # No row covers these: the card's own count, below the priced memory.
    assert co_tenancy_table(**{**table, "mesh_kind": "global"}, suite="convection_permitting") == 3
    assert co_tenancy_table(**{**table, "cells": 100_001}, suite="convection_permitting") == 3
    # co_tenancy_limits reads the same table
    limits = co_tenancy_limits(**table, free_bytes=30 * GIB, solo_required_bytes=10 * GIB,
                               suite="convection_permitting")
    assert limits == (2, 3)


def test_the_older_rows_are_read_as_before():
    assert co_tenancy_table(mesh_kind="point-cull", cells=30_120, levels=59, card_bytes=31 * GIB) == 3
    assert co_tenancy_table(mesh_kind="point-cull", cells=30_120, levels=59, card_bytes=31 * GIB, suite="hrrrv5") == 3
    assert co_tenancy_table(mesh_kind="global", cells=655_362, levels=55, card_bytes=95 * GIB) == 4
    assert co_tenancy_table(mesh_kind="point-cull", cells=50_000, levels=55, card_bytes=8 * GIB) == 1


def test_a_vr_globe_is_priced_as_a_globe_not_a_limited_area():
    assert global_ensemble.admission_configuration(VR_GLOBE_MESH_KIND, "arwen") == "global"
    assert global_ensemble.admission_configuration(VR_GLOBE_MESH_KIND, "mpas") == "global"
    assert global_ensemble.admission_configuration("point-cull", "arwen") == "limited-area"
    assert global_ensemble.admission_configuration("global", "arwen") == "global"


def test_the_roster_reads_the_kind_the_planner_named(monkeypatch):
    monkeypatch.delenv(MESH_KIND_ENV, raising=False)
    assert roster_mesh_kind(has_boundaries=False) == "global"
    assert roster_mesh_kind(has_boundaries=True) == "point-cull"
    monkeypatch.setenv(MESH_KIND_ENV, VR_GLOBE_MESH_KIND)
    assert roster_mesh_kind(has_boundaries=False) == VR_GLOBE_MESH_KIND
    assert roster_mesh_kind(has_boundaries=True) == "point-cull"     # a mesh with boundaries is a cull, whatever named
    monkeypatch.setenv(MESH_KIND_ENV, "point-cull")
    assert roster_mesh_kind(has_boundaries=False) == "global"        # a cull has boundaries; a mesh without is a globe
    monkeypatch.setenv(MESH_KIND_ENV, "torus")
    assert roster_mesh_kind(has_boundaries=False) == "global"


_PRO_6000 = {"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "free": 97_300 * 1024**2,
             "total": 97_887 * 1024**2, "sms": 188, "threads": 1536}


def test_the_mpas_roster_admission_prices_a_vr_globe_member_on_vr_globe_rows(tmp_path, monkeypatch):
    from woof.hex import mesh_rows, multi_member

    monkeypatch.setattr(global_ensemble, "_probe_cards", lambda devices: [dict(_PRO_6000)])
    monkeypatch.setattr(mesh_rows, "_dimensions", lambda path: {"nCells": ZOOM_R400_CELLS})
    seen = []
    real = device_admission.mpas_member_increment_bytes

    def spy(cells, levels, **kwargs):
        seen.append(kwargs.get("mesh_kind"))
        return real(cells, levels, **kwargs)

    monkeypatch.setattr(device_admission, "mpas_member_increment_bytes", spy)
    member = SimpleNamespace(grid=tmp_path / "zoom.grid.nc", init=None, stochastic=None, headroom_mib=None,
                             lbc_dir=None, stop_on_refusal=False)
    monkeypatch.setenv(MESH_KIND_ENV, VR_GLOBE_MESH_KIND)
    record = multi_member.admit_suite_group([("mem001", member), ("mem002", member)], None)
    assert seen[-1] == VR_GLOBE_MESH_KIND and record["mesh_kind"] == VR_GLOBE_MESH_KIND
    monkeypatch.delenv(MESH_KIND_ENV)
    multi_member.admit_suite_group([("mem001", member), ("mem002", member)], None)
    assert seen[-1] == "global"


class _Status:
    def stage(self, *a, **k):
        pass

    def step(self, *a, **k):
        pass

    def note(self, text):
        pass


def _plan(tmp_path, **extra):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    global_door.add_global_parser(commands)
    argv = ["global", "--row", "global-120km", "--cycle", "2026-10-16T00", "--work-dir", str(tmp_path)]
    for key, value in extra.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return global_door.plan(parser.parse_args(argv)), parser.parse_args(argv)


@pytest.mark.parametrize("kind", ["global", VR_GLOBE_MESH_KIND])
def test_each_group_process_is_told_the_mesh_kind(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test-allocation")
    value, args = _plan(tmp_path, source="gefs", members="1-2", members_per_card=2, devices="0")
    kinds = []

    def launch(argv, log, env):
        kinds.append(env.get(MESH_KIND_ENV))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("complete")
        return 0

    monkeypatch.setattr(global_ensemble, "_cli", launch)
    result = global_ensemble.run_forecasts(value, value["members"], args, _Status(), {}, mesh_kind=kind)
    assert result["failed"] == [] and kinds == [kind]
    assert global_ensemble.MESH_KIND_ENV == MESH_KIND_ENV


def test_group_limit_reads_the_vr_globe_rows(monkeypatch):
    rows = (CoTenancyRow(VR_GLOBE_MESH_KIND, 170_000, 59, 90 * GIB, 2, receipt="run B, 1.2x per member, 60,000 MiB",
                         suite="hrrrv5"),)
    monkeypatch.setattr(device_admission, "CO_TENANCY_ROWS", rows)
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [_PRO_6000["total"]])
    monkeypatch.setattr(global_ensemble, "memory_group_limit", lambda value, args, mesh_kind: 5)
    value = {"mesh": {"cells": ZOOM_R400_CELLS}, "vertical": {"n_vert_levels": 59},
             "commands": {"forecast": ["forecast", "--physics-suite", "hrrrv5"]}}
    auto = SimpleNamespace(members_per_card="auto", devices=None)
    assert global_ensemble.group_limit(value, auto, VR_GLOBE_MESH_KIND) == 2
    assert global_ensemble.group_limit(value, auto, "global") == 4        # no row covers it: the card's count
    other = {**value, "commands": {"forecast": ["forecast", "--physics-suite", "convection_permitting"]}}
    assert global_ensemble.group_limit(other, auto, VR_GLOBE_MESH_KIND) == 4

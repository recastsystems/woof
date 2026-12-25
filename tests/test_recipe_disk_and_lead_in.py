"""The event page's layouts count their download and preparation, and time them from their own source.

Breakage these prevent, measured on test host 4 on 2026-09-26: the event page
projected the 2021-12-10 tornado's 12 GB layout at 15.2 GiB and picked it
for a disk with 24 GiB free, and the run had written 28.9 GB by its first
forecast step (18.9 GB of HRRR files and 9.6 GB of preparation); and the
page promised 15 minutes to all pictures for that layout, whose download
and preparation alone took 707 s, because every unmeasured row was given
the two minute mean of the measured ERA5 runs.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from woof import disk_budget, download_budget

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3
#: The EF4 2021 run of the 12 GB layout: du of its run folder by part at
#: the first forecast step (downloads, chain/hrrr-root-prep, chain/run).
EF4_DOWNLOAD, EF4_PREPARATION, EF4_FIRST_FRAME = 18_879_788_730, 9_552_000_842, 547_618_443


def _ef4_floor() -> float:
    """What the run had written at its first step, plus the 15 frames and all pictures still to come.

    The run wrote classic CDF-2 frames; since 93351d1a14 the default writes
    them lossless-compressed, and the row prices the default, so its 16
    frames are counted at the stored fraction the projection uses
    (disk_budget.history_stored_fraction; the classic floor is
    tests/test_download_budget.py's, under classic_history_frames).
    """
    frames = 16 * EF4_FIRST_FRAME * disk_budget.history_stored_fraction()
    return (EF4_DOWNLOAD + EF4_PREPARATION + frames
            + disk_budget.projected_picture_bytes(386, 374, 15 * 3600, 3600))


#: The layout that ran (the 12 GB row on 2026-09-26): one 3 km grid and the HRRR request its fetch made.
EF4_GRID = {"nx": 386, "ny": 374, "nz": 49, "dx_km": 3.0, "cu_physics": 0, "parent_id": 0}
EF4_REQUEST = {"source": "hrrr", "cycle": "2021-12-10T18", "hours": 15, "area": "29.50,-97.49,43.91,-79.35"}


def _designer(tmp_path, monkeypatch):
    import sys
    monkeypatch.setenv("RECIPE_WORK", str(tmp_path / "work"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(
        "design_recipes_under_test", ROOT / "tools" / "wiki_seed" / "design_recipes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_ef4_layout_is_priced_at_the_whole_figure_it_wrote(tmp_path, monkeypatch):
    """The measured layout, priced the way a recipe row is priced (the designer's projection, whose figure the
    row saves), carries everything the run wrote.  Since the estimate rose, the 12 GB row is a smaller layout
    than the one that ran, so the measured floor is held against the layout it measured, not against
    whichever rung the row names today."""
    design = _designer(tmp_path, monkeypatch)
    document = json.loads((ROOT / "woof/gui/seed/recipes/tornado-2021-2112102054-01.json")
                          .read_text(encoding="utf-8"))
    row = next(r for r in document["recipes"][0]["cards"] if r["card_gb"] == 12)
    assert "the download is extra" not in row["disk_basis"]
    assert row["download"]["source"] == "hrrr"
    # That run fetched whole objects, before the archive subset was the default.
    fit = {"domains": [EF4_GRID], "physics": row["physics"]["profile"], "restart_interval_s": 3600.0,
           "fetch": dict(EF4_REQUEST, mode="full-file"), "chain": "prepared:hrrr"}
    projected = design.projection(fit, 15 * 3600.0, 3600.0, 3600.0)
    assert projected["download"]["bytes"] >= 0.95 * EF4_DOWNLOAD
    assert projected["total_bytes"] >= _ef4_floor(), projected["total_bytes"]


def test_every_recipe_row_counts_its_download_and_preparation():
    for path in sorted((ROOT / "woof/gui/seed/recipes").glob("*.json")):
        for recipe in json.loads(path.read_text(encoding="utf-8"))["recipes"]:
            for row in recipe["cards"]:
                if not row.get("fits"):
                    continue
                assert row["download"]["bytes"] is not None, (path.name, row["card_gb"])
                assert "the download is extra" not in row["disk_basis"], (path.name, row["card_gb"])
                assert row["disk_gib"] * GIB >= row["download"]["bytes"] + row["download"]["preparation_bytes"]


def _estimate_times():
    spec = importlib.util.spec_from_file_location(
        "estimate_times", ROOT / "tools" / "wiki_seed" / "estimate_times.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_lead_in_is_the_rows_own_download_and_preparation():
    times = _estimate_times()
    rates = times.lead_in_rates()
    document = json.loads((ROOT / "woof/gui/seed/recipes/tornado-2021-2112102054-01.json")
                          .read_text(encoding="utf-8"))
    row = next(r for r in document["recipes"][0]["cards"] if r["card_gb"] == 12)
    seconds, words = times.lead_in_seconds(row, rates)
    # 707 s measured before the first step (fetch 503 s, preparation 204 s), not the old 120 s.
    assert 0.75 * 707 <= seconds <= 1.25 * 707, seconds
    assert "HRRR" in words
    assert row["est_total_minutes"] * 60 >= seconds + row["est_minutes"] * 60 - 5 * 60


def test_an_era5_row_keeps_the_era5_lead_in():
    times = _estimate_times()
    rates = times.lead_in_rates()
    request = {"source": "era5", "cycle": "2023-10-24T12", "hours": 24, "cadence": 6,
               "area": "5.27,-109.23,26.27,-89.97", "era5_provider": "arco"}
    budget = download_budget.download_estimate(request)
    # The Otis 8 GB layout's grids, as it ran: its preparation scales with them, not with its small download.
    # The record carries its request, as build_recipes.py writes it, so the estimate prices it with this engine.
    row = {"download": dict(budget, preparation_bytes=0, chain="experiment", request=request),
           "domains": [{"nx": 136, "ny": 158, "nz": 49}, {"nx": 192, "ny": 272, "nz": 49}]}
    seconds, words = times.lead_in_seconds(row, rates)
    # Measured: fetch 153 s and preparation 23 s.
    assert 0.6 * 176 <= seconds <= 1.4 * 176, seconds
    assert "ERA5" in words

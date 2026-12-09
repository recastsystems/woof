"""Regional run labels name the shape the run builds (0.7.6 walk, fresh-regional item 8).

THE BREAKAGE: a `woof hex regional --fine-dx-m 3000` run took the table's default row `point-937m`, and every event
of the run was tagged `"row": "point-937m"`; its closing line read `point-937m 2026-12-08T17 at [46.5, -111.0]`."""
from __future__ import annotations

import inspect
import re

from woof.hex import regional_door


def _value(fine_dx_m, row_id="point-937m", row_fine=937.5):
    return {"row": {"id": row_id, "fine_dx_m": row_fine}, "fine_dx_m": fine_dx_m}


def test_the_run_label_names_the_spacing_the_run_builds() -> None:
    assert regional_door.run_row_label(_value(3000.0)) == "point-3000m"
    assert regional_door.run_row_label(_value(1875.0)) == "point-1875m"
    assert regional_door.run_row_label(_value(937.5)) == "point-937m"        # the row as declared keeps its id
    assert regional_door.run_row_label(_value(None)) == "point-937m"
    assert regional_door.run_row_label(_value(3000.0, row_id="alps", row_fine=1000.0)) == "alps@3000m"


def test_the_log_events_and_forecast_name_the_run_label_and_the_receipt_keeps_the_table_row() -> None:
    source = inspect.getsource(regional_door)
    # Every place the run names its shape goes through the label; only the receipt's "row" (a staged rerun matches
    # on the table row's id) reads the id directly.
    direct = [line.strip() for line in source.splitlines()
              if re.search(r"value\[[\"']row[\"']\]\[[\"']id[\"']\]", line)]
    assert direct == ['"row": value["row"]["id"], "source": value["source"]["id"],'], direct
    assert "row=run_row_label(value)" in source
    assert "status.done(f\"{run_row_label(value)} " in source
    assert "regional row {run_row_label(value)} at" in source

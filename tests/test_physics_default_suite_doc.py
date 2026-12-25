"""The default-suite table in docs/public/PHYSICS.md is the one the wizard binds.

The breakage it prevents (item 200 of 20 Dec 2026): the public physics page said "The HRRR default is
`thompson-mp8-ysu-mm5-noah-rte-rrtmgp-v1`", that RTE+RRTMGP is the default radiation on every route,
and that the 12 km root runs Kain-Fritsch, while the code bound
`thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1`: a forecaster read the wrong microphysics, boundary
layer, land model, radiation and convection for the default run.  This reads the table and asks
:func:`woof.physics_menu.default_profile_for` for every cell.
"""
from __future__ import annotations

import re
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "docs" / "public" / "PHYSICS.md"

#: The spacing each row stands for, in metres.
ROWS = {"below 1 km": 500.0, "1 km to 4 km": 3000.0, "4 km and coarser": 12000.0}


def _table():
    text = PAGE.read_text(encoding="utf-8")
    start = text.index("| Finest spacing | `hrrr` | `rrfs`, `gfs`, `era5` |")
    cells = {}
    for line in text[start:].splitlines()[2:]:
        if not line.startswith("|"):
            break
        row = [cell.strip() for cell in line.strip("|").split("|")]
        cells[row[0]] = (row[1].strip("`"), row[2].strip("`"))
    return text, cells


def test_every_cell_of_the_default_table_is_what_the_wizard_binds():
    from woof.physics_menu import default_profile_for

    _text, cells = _table()
    assert set(cells) == set(ROWS), cells
    wrong = []
    for label, dx in ROWS.items():
        hrrr, others = cells[label]
        if default_profile_for("hrrr", dx, 1) != hrrr:
            wrong.append((label, "hrrr", hrrr, default_profile_for("hrrr", dx, 1)))
        for source in ("rrfs", "gfs", "era5"):
            if default_profile_for(source, dx, 1) != others:
                wrong.append((label, source, others, default_profile_for(source, dx, 1)))
    assert not wrong, wrong


def test_the_page_no_longer_names_the_old_hrrr_default_as_current():
    text, _cells = _table()
    assert "The HRRR default is `thompson-mp8-ysu-mm5-noah-rte-rrtmgp-v1`" not in text
    assert "RTE+RRTMGP is the default radiation arm on\n**every** route" not in text
    assert not re.search(r"Kain-Fritsch on the 12 km root only", text)

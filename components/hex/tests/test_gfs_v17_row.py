"""The gfs_v17 suite row: GFS v17's settings in one table (src/hexcore/data/profiles/mpas-physics-suites.v1.json).

THE BREAKAGE THIS FILE PREVENTS: the gfs_v17 row is assembled piece by piece, one scheme port at a time.  A
GFS v17 namelist value that loses its source or its owner, a piece marked folded whose value no
engine word carries, or the row leaking into tempo_edmf (whose forecast must stay byte-identical)
would each make the receipt claim a GFS v17 setting that did not run.
"""

from __future__ import annotations

import re

from woof.hex import physics_suites


def _row(name):
    return next(row for row in physics_suites.load_table()["suites"] if row["name"] == name)


def test_gfs_v17_is_an_experimental_row_in_gfs_order():
    row = _row("gfs_v17")
    assert row["experimental"] is True
    assert not row.get("default")
    assert row["settings"]["physics_order"] == "gfs_v17_group"
    assert "gfs_v17" in physics_suites.suite_names()


def test_every_gfs_v17_value_names_its_source_and_its_piece():
    row = _row("gfs_v17")
    table = row["gfs_v17_namelist"]
    # The words GFS v17's namelist and the suite file decide.
    for word in ("imp_physics", "dt_inner", "sedi_semi", "decfl", "ltaerosol", "lthailaware",
                 "satmedmf", "isatmedmf", "imfdeepcnv", "imfshalcnv", "lsm", "nstf_name",
                 "gwd_opt", "do_ugwp_v1", "do_gsl_drag_ls_bl", "do_gsl_drag_tofd", "cdmbgwd",
                 "oz_phys_2015", "h2o_phys", "do_rrtmgp", "rrtmgp_ngptslw", "rrtmgp_ngptssw",
                 "iovr", "iaer", "fhswr", "fhlwr", "tend_opt_pbl", "tend_opt_gwd"):
        assert word in table, word
    for word, entry in table.items():
        assert set(entry) == {"value", "source", "carried_by", "piece"}, word
        assert str(entry["source"]).strip(), word
        assert str(entry["piece"]).strip(), word
        # The piece is printed with the row: a physics component in words, never a build label.
        assert " " in entry["piece"] and "lane" not in entry["piece"].lower(), (word, entry["piece"])
    open_pieces = sorted({e["piece"] for e in table.values() if e["carried_by"] is None})
    assert list(row["open_pieces"]) == open_pieces
    # Every open piece is named among the row's known differences, so the receipt lists it.
    differences = " ".join(row["differences_from_shaped_after"])
    for piece in open_pieces:
        if piece == "suite driver":
            continue
        assert piece in differences, piece


def test_gfs_v17_row_text_names_no_build_label():
    row = _row("gfs_v17")
    text = " ".join([row["describes"], *row["differences_from_shaped_after"], *row["settings_why"].values()])
    assert " lane" not in text.lower(), text
    labels = re.findall(r"\bad:[a-z][a-z-]*|\b(?:int|guard)\d\b", text)   # a colon-prefixed or numbered build label
    assert not labels, labels


def test_tempo_edmf_is_untouched_by_the_gfs_row():
    row = _row("tempo_edmf")
    assert "physics_order" not in row.get("settings", {})
    assert row["settings"] == {"tempo_version": "v3.2.5", "shcu_physics": 4, "shalconv": 0}

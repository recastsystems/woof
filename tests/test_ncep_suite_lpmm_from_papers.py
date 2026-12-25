"""rw-href's localized probability-matched mean (HREF's lpmm file) is the one written from the papers.

Breakage this prevents: shipping a port of HREF's lpm.f, or losing the lpmm file. lpm.f was written at CAPS
(University of Oklahoma), so it is not US government work, and the HREF repository carries no licence, so we may
not port it. The lpmm file is made by rw-href/src/lpmm.rs, written fresh from Clark (2017, Wea. Forecasting 32,
1569-1583) and Snook et al. (2019). These tests fail if a function or call named like the port comes back, if
lpmm.rs stops citing Clark (2017), or if the table or its generator drop the three lpmm rows.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "tools" / "rustwx" / "crates" / "rw-href"


def test_the_href_table_has_the_three_lpmm_rows():
    table = ROOT / "woof" / "data" / "ncep_suite" / "href_conus_v3.tsv"
    with table.open(newline="") as fh:
        rows = [r for r in csv.reader(fh, delimiter="\t") if r]
    lpmm = sorted((r[0], r[2], r[20]) for r in rows if len(r) > 20 and r[1] == "lpmm")
    # (period, seq, window hours): hourly 1 h; three-hourly 1 h and 3 h.
    assert lpmm == [("hourly", "1", "1"), ("three", "1", "1"), ("three", "2", "3")], lpmm
    for r in rows:
        if len(r) > 1 and r[1] == "lpmm":
            assert r[23] == "lpmm", "an lpmm row must use the lpmm method"
            assert r[-1] == "wt ens mean:process=200"


def test_the_table_generator_makes_lpmm_rows():
    text = (CRATE / "tools" / "gen_table.py").read_text()
    types = re.search(r"^TYPES = \[(.*)\]$", text, re.M)
    assert types, "gen_table.py has no TYPES line"
    assert '"lpmm"' in types.group(1)


def test_rw_href_has_no_lpm_port_and_cites_the_papers():
    src = "\n".join(p.read_text() for p in sorted((CRATE / "src").rglob("*.rs")))
    assert not re.search(r"\bfn\s+lpm\b", src), "rw-href defines fn lpm"
    assert not re.search(r"\blpm\s*\(", src), "rw-href calls an lpm()"
    assert "pmatch_mean_loc" not in src
    lpmm = (CRATE / "src" / "lpmm.rs").read_text()
    assert "Clark, A. J., 2017" in lpmm and "1569-1583" in lpmm, "lpmm.rs must cite Clark (2017)"
    assert "Ebert, E. E., 2001" in lpmm
    assert "pub fn local_pm_mean" in lpmm

"""Two user pages say what a file in the tree says, and are checked against it.

* docs/adjoint.md's refusal table said the large-eddy family was proven on "none yet" while
  woof/ad/regional/PROVEN.json listed sm_89 and sm_120 for it (3.0.8 candidate, 1 Dec 2026).
* The README said the default geography is about 2.7 GB to download and 34 GB unpacked; docs/public/SETUP.md said
  2.2 GB and 35 GB. The pinned table (woof.geog_assets.GEOG_ARCHIVES, default rows) sums to 2.71 GB and 33.6 GB.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_the_adjoint_refusal_table_reads_proven_json() -> None:
    proven = json.loads((REPO_ROOT / "woof/ad/regional/PROVEN.json").read_text(encoding="utf-8"))
    text = (REPO_ROOT / "docs/adjoint.md").read_text(encoding="utf-8")
    # Since 3.0.11 an unmeasured architecture runs with one line, so the page names the les family's measured
    # architectures in its card-architecture paragraph instead of a refusal row.
    said = re.search(r"Today the record lists (.*?)\(no kernel is left out\)", " ".join(text.split()))
    assert said, "docs/adjoint.md no longer names the les family's PROVEN.json architectures"
    named = set(re.findall(r"sm_\d+", said.group(1)))
    assert sorted(named) == sorted(proven["families"]["les"]["proven_on"]), (said.group(1),)


def _default_bill() -> tuple[float, float]:
    from woof.geog_assets import GEOG_ARCHIVES
    rows = [a for a in GEOG_ARCHIVES if a.fetch_by_default and not a.licence_hold]
    return (sum(a.archive_bytes for a in rows) / 1e9, sum(a.extracted_bytes for a in rows) / 1e9)


def _wrf_bill() -> tuple[float, float]:
    """``--datasets wrf``: GB to download, GB unpacked (README.md, in the unit every other page uses since 1.2.3)."""
    from woof.geog_assets import GEOG_ARCHIVES, GEOG_CONSUMER_WRF
    rows = [a for a in GEOG_ARCHIVES if a.fetch_by_default and not a.licence_hold and GEOG_CONSUMER_WRF in a.required_by]
    return (sum(a.archive_bytes for a in rows) / 1e9, sum(a.extracted_bytes for a in rows) / 1e9)


def test_the_geography_size_is_one_number_in_both_pages() -> None:
    download, unpacked = _default_bill()
    # A page's lines are re-wrapped as it is edited: the sentence is read with its line breaks as spaces.
    readme = " ".join((REPO_ROOT / "README.md").read_text(encoding="utf-8").split())
    setup = " ".join((REPO_ROOT / "docs/public/SETUP.md").read_text(encoding="utf-8").split())
    said = []
    # Recast WOOF's README states the regional set, `fetch-geog --datasets wrf`, not the default set: it is read
    # against that set's rows of the same pinned table.
    m = re.search(r"`fetch-geog --datasets wrf` downloads.*?about ([\d.]+) GB, about ([\d.]+) GB\s+unpacked", readme,
                  re.S)
    assert m, "README no longer states the geography download"
    wrf_download, wrf_unpacked = _wrf_bill()
    assert abs(float(m.group(1)) - wrf_download) <= 0.1, ("README.md", float(m.group(1)), round(wrf_download, 2))
    assert abs(float(m.group(2)) - wrf_unpacked) <= 0.5, ("README.md", float(m.group(2)), round(wrf_unpacked, 1))
    m = re.search(r"default geography set is about ([\d.]+) GB to download and ([\d.]+) GB unpacked", setup)
    assert m, "docs/public/SETUP.md no longer states the geography download"
    said.append(("docs/public/SETUP.md", float(m.group(1)), float(m.group(2))))
    for page, d, u in said:
        assert abs(d - download) <= 0.1, (page, d, round(download, 2))
        assert abs(u - unpacked) <= 0.5, (page, u, round(unpacked, 1))

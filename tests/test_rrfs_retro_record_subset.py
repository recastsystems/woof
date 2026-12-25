"""The RRFS retrospective row fetches only the records the start reads.

THE BREAKAGE (3.0.19): the rrfs-public row required the .idx beside every retrospective file and then moved the
whole object anyway (865-965 MB per lead), because its record selection had never been measured. The retrospective
prslev file is the operational prslev and 2dfld pair in one file, read by the same packaged profile in both roles,
so it takes the live rrfs row's two selections together: 480 records, 331-381 MB per lead on eight indexes of the
three seasons, and the cut file decodes to the same canonical fields as the whole one.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROUTES = REPO / "woof" / "authorities" / "rw-wps-fetch-routes.v1.json"
BYTES = REPO / "woof" / "data" / "download-bytes.v1.json"


def _routes():
    return json.loads(ROUTES.read_text(encoding="utf-8"))["routes"]


def test_the_retrospective_row_selects_what_the_live_pair_selects():
    routes = _routes()
    retro, live = routes["rrfs-public"], routes["rrfs"]
    assert retro["record_subset"]["supported"] is True
    (row,) = retro["files"]
    assert row["idx_sidecar"] == ".idx"
    wanted = [rule for f in live["files"] for rule in f["record_index"]["select"]]
    assert row["record_index"]["format"] == "ncep-idx"
    assert row["record_index"]["select"] == wanted


def test_a_retrospective_plan_names_every_record_the_start_binds():
    from woof.fetch import record_profile_plan
    from woof.fetch_routes import resolve_request
    from woof.source_adapters import get_source_adapter
    from woof.source_authorities import packaged_authorities

    profile = get_source_adapter("rrfs-public").packaged_profile
    plan = record_profile_plan(resolve_request("rrfs-public", cycle=datetime(2024, 5, 2, 12), hours=1), profile)
    mapping = json.loads(packaged_authorities(profile)["mapping"].read_text(encoding="utf-8"))
    levels = mapping["coordinates"]["vertical"]["levels"]
    assert len(levels) == 45
    for obj in plan.objects:
        assert obj.role == "prslev"

        def accepts(name, level):
            return any(re.fullmatch(v, name) and re.fullmatch(lev, level) for v, lev in obj.record_index["select"])

        for name in ("HGT", "TMP", "SPFH", "UGRD", "VGRD", "CLMR", "ICMR", "RWMR", "SNMR", "GRLE"):
            assert all(accepts(name, f"{p / 100:g} mb") for p in levels), name
        for name in ("PRES", "HGT", "TMP", "LAND", "ICEC", "WEASD", "SNOD", "CNWAT"):
            assert accepts(name, "surface"), name
        assert accepts("RH", "2 m above ground") and accepts("UGRD", "10 m above ground")
        for depth in ("0-0", "0.01-0.01", "0.04-0.04", "0.1-0.1", "0.3-0.3", "0.6-0.6", "1-1", "1.6-1.6", "3-3"):
            assert accepts("TSOIL", f"{depth} m below ground") and accepts("SOILW", f"{depth} m below ground"), depth
        assert not accepts("DZDT", "500 mb") and not accepts("REFC", "entire atmosphere")


def test_the_download_price_is_the_selected_records():
    rows = json.loads(BYTES.read_text(encoding="utf-8"))["downloads"]
    (row,) = [r for r in rows if r["source"] == "rrfs-public"]
    assert row["objects"]["prslev"] < 400_000_000

"""An RRFS ensemble (REFS) member composes on its own through the engine door.

`woof fetch --source rrfs-ens` plus `woof source-intermediate --fetch-dir`
alone turn a published member into WPS intermediates the hex producer init
(hrrrv5), the hex door's case 7 and WOOF-ArWen accept.  Each test names the
breakage it prevents.  The two tests at the end read a real fetch and a real
deterministic WPS file when WOOF_REFS_FETCH_DIR / WOOF_REFS_RRFS_MET name
them (the proof run on the 2026-12-07 00Z case sets both); otherwise they
skip.
"""
from __future__ import annotations

import json
import os
from argparse import Namespace
from datetime import datetime
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from woof import fetch, fetch_routes, source_intermediate
from woof.mapped_composition import load_composition
from woof.source_authorities import packaged_authorities, packaged_contributing_mappings

AUTHORITIES = Path(source_intermediate.__file__).with_name("authorities")
BASE = "rrfs-ens-member-companion-grib2-v1"
CONDENSATE = "rrfs-ens-member-companion-condensate-grib2-v1"
DETERMINISTIC = "rrfs-conus-prslev-2dfld-with-in-band-terrain-and-ruc9-node-soil-hex-state"
CONDENSATES = ["cloud_water_mixing_ratio", "cloud_ice_mixing_ratio", "rain_water_mixing_ratio",
               "snow_mixing_ratio", "graupel_or_hail_mixing_ratio"]
CYCLE = datetime(2026, 12, 7, 0)


def _composition_name(profile: str) -> str:
    return json.loads(packaged_authorities(profile)["composition"].read_text(encoding="utf-8"))["name"]


def _contract() -> dict:
    return json.loads((AUTHORITIES / "wps-intermediate-fields.v1.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("profile", [BASE, CONDENSATE])
def test_member_compositions_write_the_deterministic_starts_map_source(profile):
    # Breakage: the member composition fell to "rw-wps composed canonical state", and rw_mpas_init_v831 case 7 then
    # refused soil byte-identical to the rrfs start's ("first-guess soil column is incomplete"); the producer's
    # boundary recipe keys on the same label (RAP|HRRR|RRFS).
    sources = _contract()["map_sources"]
    assert sources[_composition_name(profile)] == sources[DETERMINISTIC] == "NCEP HRRR Model"


def test_the_alaska_hrrrs_soil_is_labelled_as_hrrrs():
    # Breakage: without the label the start program of woof hex takes SOILT000 to SOILT300 for another model's levels
    # and refuses the column ("first-guess soil column is incomplete"), so no RUC-soil suite started from it.
    assert _contract()["map_sources"][_composition_name("hrrr-ak-prs-grib2-v1")] == "NCEP HRRR Model"


def test_condensate_profile_lends_the_five_condensates_through_the_state_mapping():
    # Breakage: a member start is dry as published (qc/qr/qi/qs/qg all 0 at init), so f001 is spin-up.
    authorities = packaged_authorities(CONDENSATE)
    composition = load_composition(authorities["composition"], authorities["mapping"])
    companion = composition["field_sources"]["deterministic_companion"]["companion"]
    assert companion["lent_columns"] == CONDENSATES
    state = packaged_contributing_mappings(CONDENSATE)["rrfs_ens_companion_mapping"]
    assert state.name == "rw-wps-rrfs-prslev-2dfld-state-grib2.mapping.json"
    # the member mapping is the base profile's own file: one mapping, two compositions
    assert authorities["mapping"] == packaged_authorities(BASE)["mapping"]
    written = {binding["wps"] for binding in _contract()["bindings"]
               if _composition_name(CONDENSATE) in binding.get("compositions", ())}
    assert written == {"QC", "QI", "QR", "QS", "QG", "RH", "LAKESKIN"}  # the last two: every member composition writes them


def test_a_lent_column_the_primary_publishes_is_refused():
    authorities = packaged_authorities(CONDENSATE)
    raw = json.loads(authorities["composition"].read_text(encoding="utf-8"))
    raw["field_sources"]["deterministic_companion"]["companion"]["lent_columns"] = ["air_temperature_2m"]
    with pytest.raises(ValueError, match="lends 'air_temperature_2m' whole, but the primary mapping declares it"):
        load_composition(authorities["composition"], authorities["mapping"], _raw=raw)


def _fake_fetch(tmp_path: Path, *, with_extra: bool) -> Path:
    files = []
    for lead in (0, 1, 2):
        for role, stem in (("prslevnomads", "m001.prslevnomads"), ("2dfldnomads", "m001.2dfldnomads")):
            files.append({"role": role, "lead": lead,
                          "relpath": f"upstream/rrfsens.20261207/00/m001/rrfs.t00z.{stem}.3km.f{lead:03d}.conus.grib2"})
        for role, stem in (("companion_prslev", "prslev"), ("companion_2dfld", "2dfld")):
            files.append({"role": role, "lead": lead,
                          "relpath": f"upstream/rrfs.20261207/00/rrfs.t00z.{stem}.3km.f{lead:03d}.conus.grib2"})
    prep = {"source": "rrfs-ens", "member_set": "rrfs-ops-subset-grib2-members-v1",
            "supplement_role": "rrfs_ens_member_in_band_surface",
            "primary_files": [f["relpath"] for f in files if f["role"] in ("prslevnomads", "2dfldnomads")],
            "supplement_files": [f["relpath"] for f in files if f["role"] == "2dfldnomads"]}
    if with_extra:
        prep["extra_supplements"] = [{"role": "rrfs_ens_companion_data", "files": [
            f["relpath"] for f in files if f["role"].startswith("companion_")]}]
    manifest = {"request": {"source": "rrfs-ens", "cycle": "2026-12-07T00Z", "member": "m001", "leads": [0, 1, 2]},
                "files": files, "prep": prep, "complete": True}
    (tmp_path / "fetch-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("with_extra", [True, False], ids=["manifest-row", "legacy-manifest"])
def test_fetch_dir_alone_carries_the_companion(tmp_path, with_extra):
    # Breakage: --fetch-dir alone refused "missing rrfs_ens_companion_data"; the companion's four files per lead had
    # to be passed by hand as --supplement.  A 3.0.12 manifest (no extra_supplements row) is read through the table.
    source, primary, supplements = source_intermediate._fetch_inputs(_fake_fetch(tmp_path, with_extra=with_extra))
    assert source == "rrfs-ens"
    assert len(primary) == 6
    companion = supplements["rrfs_ens_companion_data"]
    assert len(companion) == 6
    assert all("/rrfs.20261207/00/rrfs.t00z." in path.as_posix() for path in companion)
    assert len(supplements["rrfs_ens_member_in_band_surface"]) == 3


def test_fetch_manifest_names_the_extra_supplements_and_only_for_that_route():
    member = fetch_routes.resolve_request("rrfs-ens", cycle=CYCLE, hours=1, member="m001")
    payload = fetch_routes._plan_manifest(member, [], None, {})
    rows = payload["prep"]["extra_supplements"]
    assert [row["role"] for row in rows] == ["rrfs_ens_companion_data"]
    assert len(rows[0]["files"]) == 4 and all("rrfs.t00z.prslev" in name or "rrfs.t00z.2dfld" in name
                                               for name in rows[0]["files"])
    deterministic = fetch_routes.resolve_request("rrfs", cycle=CYCLE, hours=1)
    assert "extra_supplements" not in fetch_routes._plan_manifest(deterministic, [], None, {})["prep"]


def test_record_profiles_are_named_per_file_role():
    # Breakage: `woof fetch --record-profile rrfs-ens-member-companion-grib2-v1` refused ("cannot be named by the NCEP
    # index": the member's DPT 2 m), and one mapping for every file would have cut the companion to 14 levels.
    plan = fetch_routes.resolve_request("rrfs-ens", cycle=CYCLE, hours=0, member="m001")
    base = fetch.profile_role_record_levels(plan, BASE)

    def isobaric(pairs):
        # the per-file domain filter (the route row's own record_index) keeps only these on a pressure file
        return {var: len([level for level in levels if level.endswith(" mb")]) for var, levels in pairs.items()
                if any(level.endswith(" mb") for level in levels)}

    assert isobaric(base["prslevnomads"]) == {"HGT": 14, "TMP": 14, "SPFH": 14, "UGRD": 14, "VGRD": 14}
    assert "2 m above ground" in base["2dfldnomads"]["DPT"]
    assert isobaric(base["companion_prslev"]) == {"HGT": 45, "TMP": 45, "SPFH": 45, "UGRD": 45, "VGRD": 45}
    assert len(base["companion_2dfld"]["TSOIL"]) == len(base["companion_2dfld"]["SOILW"]) == 9
    assert "PRES" not in base["companion_2dfld"]           # the member's own surface pressure is used
    condensate = fetch.profile_role_record_levels(plan, CONDENSATE)
    for name in ("CLMR", "ICMR", "RWMR", "SNMR", "GRLE"):
        assert isobaric(condensate["companion_prslev"])[name] == 45
    assert condensate["prslevnomads"] == base["prslevnomads"]
    assert fetch.profile_role_record_levels(fetch_routes.resolve_request("rrfs", cycle=CYCLE, hours=0),
                                            "rrfs-prslev-2dfld-state-grib2-v1") is None


def test_only_the_asked_valid_times_are_composed_one_per_engine(tmp_path):
    # Breakage: the mapped engine composed every lead in the fetch dir whatever --valid-time said: 7 leads reached
    # 52-56 GB and were killed, priced at 2.6 GB a time (369 x 279 box, 2026-12-07).
    fetch_dir = _fake_fetch(tmp_path, with_extra=True)
    source, inputs, supplements = source_intermediate._fetch_inputs(fetch_dir)
    composition = packaged_authorities(BASE)["composition"]
    args = Namespace(fetch_dir=fetch_dir, valid_time=["2026-12-07T01:00:00"], member="1")
    batches = source_intermediate._time_batches(args, composition, inputs, supplements)
    assert list(batches) == ["2026-12-07T01:00:00"]
    files, extra, lead = batches["2026-12-07T01:00:00"]
    assert lead == 1 and len(files) == 2 and all("f001" in path.name for path in files)
    assert len(extra["rrfs_ens_companion_data"]) == 2 and len(extra["rrfs_ens_member_in_band_surface"]) == 1
    every = source_intermediate._time_batches(Namespace(fetch_dir=fetch_dir, valid_time=[], member="1"), composition, inputs,
                                              supplements)
    assert list(every) == [f"2026-12-07T0{hour}:00:00" for hour in range(3)]
    with pytest.raises(ValueError, match=r"--valid-time 2026-12-07T05:00:00 is not in the fetch .* f000, f001, f002"):
        source_intermediate._time_batches(Namespace(fetch_dir=fetch_dir, valid_time=["2026-12-07T05:00:00"],
                                                    member="1"),
                                          composition, inputs, supplements)
    # a composition with no companion keeps the one-process compose
    assert source_intermediate._time_batches(
        args, packaged_authorities("rrfs-prslev-2dfld-state-grib2-v1")["composition"], inputs, supplements) is None


def test_a_member_fetch_without_member_or_with_a_wps_time_is_refused_in_one_line(tmp_path):
    # Breakage: without --member the compose ran and the export ended "wps requires one matching valid-time/member,
    # found 0"; a WPS-style time ended in strptime's own words.
    fetch_dir = _fake_fetch(tmp_path, with_extra=True)
    source, inputs, supplements = source_intermediate._fetch_inputs(fetch_dir)
    composition = packaged_authorities(BASE)["composition"]
    with pytest.raises(ValueError, match=r"holds member m001: pass --member 1 --member-identity rrfs-ops-subset-grib2-members-v1$"):
        source_intermediate._time_batches(Namespace(fetch_dir=fetch_dir, valid_time=[], member=None), composition,
                                          inputs, supplements)
    with pytest.raises(ValueError, match=r"--valid-time 2026-12-07_01:00:00: write it as YYYY-MM-DDTHH:MM:SS"):
        source_intermediate._time_batches(Namespace(fetch_dir=fetch_dir, valid_time=["2026-12-07_01:00:00"],
                                                    member="1"), composition, inputs, supplements)


def test_companion_cache_moves_each_object_once(tmp_path):
    slot = tmp_path / "cache" / "rrfs.20261207" / "00" / "sel-0" / "rrfs.t00z.prslev.3km.f000.conus.grib2"
    calls = []

    def download_into(dest):
        def download():
            calls.append(dest)
            dest.write_bytes(b"GRIB-companion")
            return {"name": dest.name, "bytes": dest.stat().st_size, "sha256": "x" * 64}
        return download

    first = tmp_path / "m001" / "upstream" / slot.name
    second = tmp_path / "m002" / "upstream" / slot.name
    one = fetch_routes._through_companion_cache(slot, first, download_into(first), progress=lambda *_: None,
                                                source="rrfs-ens")
    two = fetch_routes._through_companion_cache(slot, second, download_into(second), progress=lambda *_: None,
                                                source="rrfs-ens")
    assert calls == [first]
    assert one["downloaded"] and not two["downloaded"] and two["reused"]
    assert one["sha256"] == two["sha256"]
    assert first.stat().st_ino == second.stat().st_ino == slot.stat().st_ino


def test_companion_cache_slot_is_per_cycle_and_selection(tmp_path):
    plan = fetch_routes.resolve_request("rrfs-ens", cycle=CYCLE, hours=0, member="m002")
    from dataclasses import replace
    plan = replace(plan, companion_cache=tmp_path)
    slots = {obj.role: fetch_routes._companion_cache_slot(plan, obj) for obj in plan.objects}
    assert slots["prslevnomads"] is None and slots["2dfldnomads"] is None
    assert slots["companion_prslev"].parent.parent == tmp_path / "rrfs.20261207" / "00"
    assert slots["companion_prslev"].name == "rrfs.t00z.prslev.3km.f000.conus.grib2"


def test_member_compose_marker():
    assert source_intermediate.MEMBER_COMPOSE == "gpuwm-member-compose-v1"


MEMBER_PROFILES = [BASE, CONDENSATE, "rrfs-ens-ak-member-companion-grib2-v1",
                   "rrfs-ens-hi-member-companion-grib2-v1", "rrfs-ens-pr-member-companion-grib2-v1"]


@pytest.mark.parametrize("profile", MEMBER_PROFILES)
def test_member_compositions_write_2m_relative_humidity_from_the_members_own_dewpoint(profile):
    # Breakage: every REFS member start had q2 = 0 and rh2 = 0 over the whole mesh on both hex routes, because the
    # producer (v831, rw_mpas_init) takes q2/rh2 from RH@200100 and the member compositions wrote SPECHUMD@200100
    # only (check-engine-member-compose must-fix 1, 7 Dec 2026).
    name = _composition_name(profile)
    (binding,) = [b for b in _contract()["bindings"] if b.get("field") == "relative_humidity_2m"]
    assert binding["wps"] == "RH" and binding["axis"] == "surface"
    assert name in binding["compositions"]
    mapping = json.loads(packaged_authorities(profile)["mapping"].read_text(encoding="utf-8"))
    field = mapping["fields"]["relative_humidity_2m"]
    assert field["selectors"] == [] and field["units"] == {"source": "%", "target": "%"}
    (derivation,) = [d for d in mapping["derivations"] if d["name"] == field["derivation"]]
    assert derivation == {"name": "relative-humidity-2m-from-dewpoint", "operation": "relative_humidity_from_dewpoint",
                          "dewpoint": "dewpoint_2m", "temperature": "air_temperature_2m"}
    # the member's own 2 m pair, never the companion's
    assert mapping["fields"]["dewpoint_2m"]["selectors"] and mapping["fields"]["air_temperature_2m"]["selectors"]


# --- on the real case ----------------------------------------------------------------------------------------------

def _wps_headers(path: Path) -> dict[str, dict]:
    """``{FIELD@LEVEL: header}`` of a WPS v5 intermediate (big-endian Fortran records)."""

    def records(stream):
        while True:
            head = stream.read(4)
            if len(head) < 4:
                return
            size = struct.unpack(">i", head)[0]
            body = stream.read(size)
            stream.read(4)
            yield body

    found = {}
    with open(path, "rb") as stream:
        it = records(stream)
        for version in it:
            header = next(it)
            projection = next(it)
            next(it)  # wind rotation flag
            next(it)  # data
            field = header[60:69].decode().strip()
            level = struct.unpack(">f", header[140:144])[0]
            found[f"{field}@{level:g}"] = {"map_source": header[28:60].decode().strip(),
                                           "shape": struct.unpack(">ii", header[144:152]),
                                           "projection": struct.unpack(">i", header[152:156])[0],
                                           "grid": projection}
    return found


REAL_FETCH = os.environ.get("WOOF_REFS_FETCH_DIR")
REAL_RRFS_MET = os.environ.get("WOOF_REFS_RRFS_MET")


@pytest.mark.skipif(not REAL_FETCH, reason="set WOOF_REFS_FETCH_DIR to a 7-lead rrfs-ens fetch")
def test_real_member_seven_leads_stream_inside_the_printed_price(tmp_path):
    box = os.environ.get("WOOF_REFS_BOX", "38.0,-79.599764,0.025,0.025,369,279")
    request = json.loads((Path(REAL_FETCH) / "fetch-manifest.json").read_text(encoding="utf-8"))["request"]
    member = str(int(str(request["member"]).lstrip("m")))
    command = ["/usr/bin/time", "-f", "MAXRSS_KB %M", sys.executable, "-m", "woof.cli", "source-intermediate",
               "--source", "rrfs-ens", "--fetch-dir", REAL_FETCH, "--member", member,
               "--member-identity", "rrfs-ops-subset-grib2-members-v1", "--target-latlon", box,
               "--soil-set", "nodes", "--out-dir", str(tmp_path / "met"), "--prefix", "MET",
               "--work-dir", str(tmp_path / "work"), "--workers", "4"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    peak = int(next(line for line in done.stderr.splitlines() if line.startswith("MAXRSS_KB")).split()[1]) * 1024
    prices = [json.loads(line)["one_time_peak_bytes"] for line in done.stdout.splitlines()
              if line.startswith("{") and '"compose_price"' in line]
    written = json.loads(done.stdout.splitlines()[-1])["written"]
    assert len(written) == 7 and len(prices) == 7
    assert peak <= max(prices), f"peak RSS {peak} above the printed price {max(prices)}"
    headers = _wps_headers(Path(written[0]["output"]["path"]))
    assert {header["map_source"] for header in headers.values()} == {"NCEP HRRR Model"}
    assert "RH@200100" in headers and "SPECHUMD@200100" in headers  # q2/rh2 = 0 in member starts
    if REAL_RRFS_MET:
        deterministic = _wps_headers(Path(REAL_RRFS_MET))
        shared = sorted(set(headers) & set(deterministic))
        assert len(shared) >= 20, sorted(headers)
        for key in shared:
            assert headers[key]["map_source"] == deterministic[key]["map_source"]
            assert headers[key]["projection"] == deterministic[key]["projection"]
            assert headers[key]["grid"] == deterministic[key]["grid"]

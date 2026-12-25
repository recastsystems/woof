"""Regression for the operational RRFS initial state on the pressure-level route."""
from datetime import datetime
import json
import re

from woof.boundary_fields import source_boundary_species
from woof.fetch import record_profile_plan
from woof.fetch_routes import resolve_request
from woof.initial_source import initial_state_profile, read_initial_inputs
from woof.source_authorities import packaged_authorities
from woof.source_adapters import get_source_adapter

HYDRO = {"CLMR": ("cloud_water_mixing_ratio", 22), "ICMR": ("cloud_ice_mixing_ratio", 23),
         "RWMR": ("rain_water_mixing_ratio", 24), "SNMR": ("snow_mixing_ratio", 25),
         "GRLE": ("graupel_or_hail_mixing_ratio", 32)}


def test_rrfs_ops_keeps_echoes_from_index_to_default_initial_mapping(tmp_path):
    # f003 and the zero-hour analysis must both bind the hydrometeor octets.
    plan = record_profile_plan(resolve_request("rrfs", cycle=datetime(2026, 12, 11, 21), hours=3),
                               initial_state_profile("rrfs"))
    for name in ("prslev", "2dfld"):
        (tmp_path / name).touch()
    path = tmp_path / "initial-inputs.json"
    path.write_text(json.dumps({"schema": "gpuwm-initial-source-v1", "source": "rrfs",
                                "input_files": ["prslev", "2dfld"], "supplements": {}}))
    profile = read_initial_inputs(path)["profile"]
    assert profile == initial_state_profile("rrfs") == "rrfs-prslev-2dfld-state-grib2-v1"
    mapping = json.loads(packaged_authorities(profile)["mapping"].read_text())
    levels = mapping["coordinates"]["vertical"]["levels"]
    assert len(levels) == 45
    for obj in plan.objects:
        def accepts(name, level):
            return any(re.fullmatch(v, name) and re.fullmatch(l, level)
                       for v, l in obj.record_index["select"])
        if obj.role == "2dfld":
            assert accepts("RH", "2 m above ground")
            continue
        assert obj.role == "prslev"
        assert not accepts("RWMR", "surface")
        for name, (field, code) in HYDRO.items():
            assert all(accepts(name, f"{p / 100:g} mb") for p in levels), name
            selector, = mapping["fields"][field]["selectors"]
            assert tuple(selector[k] for k in ("discipline", "category", "parameter", "level_type")) == (0, 1, code, 100)
    assert get_source_adapter("rrfs-public").packaged_profile == profile


def test_default_rrfs_keeps_echoes_in_the_packed_start(monkeypatch, tmp_path):
    """A sparse echo on the file's 45 pressure levels must reach every mass tracer."""
    import numpy as np
    import test_mapped_frameset_streaming as source
    from test_mapped_snapshot_packing import _with_hydrometeors
    from woof.fetch import mapped_record_levels
    from woof.mapped_source import mapped_frames_to_regular_snapshots

    profile = initial_state_profile("rrfs")
    mapping = json.loads(packaged_authorities(profile)["mapping"].read_text())
    levels = sorted(mapping["coordinates"]["vertical"]["levels"], reverse=True)
    monkeypatch.setattr(source, "_LEVELS", tuple(levels))
    monkeypatch.setattr(source, "_NZ", len(levels))
    monkeypatch.setattr(source, "_NY", 3)
    monkeypatch.setattr(source, "_NX", 4)
    frame = source._one_frame()
    selections = mapped_record_levels("rrfs", profile=profile)
    records = {}
    targets = dict(CLMR="QC", ICMR="QI", RWMR="QR", SNMR="QS", GRLE="QG")
    for i, name in enumerate(targets):
        values = np.zeros((45, 3, 4), dtype=np.float64)
        values[:, 1, 2] = (i + 1) * np.arange(1, 46) * 1e-6
        records[name] = values
    path = tmp_path / "echoes.npz"
    np.savez(path, **records)
    with np.load(path) as fields:
        selected = {HYDRO[k][0]: fields[k] for k in targets if k in selections}
        mapped = _with_hydrometeors(frame, selected)
        initial, = mapped_frames_to_regular_snapshots((mapped,), initialize_absent_hydrometeors=True)
        for name, code in targets.items():
            assert np.count_nonzero(initial.fields[code]) == 45, name
            np.testing.assert_array_equal(initial.fields[code], fields[name])


def test_rrfs_and_rap_edges_carry_the_five_masses_their_files_hold():
    """Breakage: the edge rows of a run from RRFS or RAP carried water vapour only, so no cloud and no rain came in
    through the edges and the storms of the driving model stopped at them, although every file holds the five."""
    for source, ice in (("rrfs", "ICMR"), ("rap13", "CIMIXR")):
        profile = get_source_adapter(source).packaged_profile
        assert profile == initial_state_profile(source)
        assert source_boundary_species(source) == ("qc", "qr", "qi", "qs", "qg"), source
        # Every lead of the window is fetched with the five, on every level the mapping reads.
        levels = json.loads(packaged_authorities(profile)["mapping"].read_text())["coordinates"]["vertical"]["levels"]
        window = resolve_request(source, cycle=datetime(2026, 12, 11, 21), hours=3)
        rows = [obj for obj in window.objects if obj.role in ("prslev", "wrfprs")]
        assert len({obj.lead for obj in rows}) == 4
        for obj in rows:
            for name in ("CLMR", ice, "RWMR", "SNMR", "GRLE"):
                assert all(any(re.fullmatch(v, name) and re.fullmatch(l, f"{level / 100:g} mb")
                               for v, l in obj.record_index["select"]) for level in levels), (source, obj.lead, name)
    assert source_boundary_species("rrfs-public") == ("qc", "qr", "qi", "qs", "qg")
    # A REFS member publishes none; the deterministic run's five are lent to its start alone.
    assert source_boundary_species("rrfs-ens") == ()


def test_the_wrf_choice_keeps_the_rrfs_start_and_leaves_its_edges_with_vapour_alone():
    """Strict numerics (cloud_fields = "wrf") gives what every release gave: the five in the start, vapour at the edges."""
    from woof.ingest.source_cloud import edge_species, edges_left_out, left_out
    for source in ("rrfs", "rap13", "rrfs-public"):
        mapping = json.loads(packaged_authorities(get_source_adapter(source).packaged_profile)["mapping"].read_text())
        assert edge_species(mapping, "source") == ("qc", "qr", "qi", "qs", "qg")
        assert edge_species(mapping, "wrf") == ()
        # The prepared start names the choice, so edges made one way are never taken for the other.
        assert not left_out(mapping["name"], "wrf") and edges_left_out(mapping["name"], "wrf")
        assert not edges_left_out(mapping["name"], "source")


def test_an_rrfs_run_starts_from_its_own_first_frame_and_a_refs_member_from_its_lent_one():
    """RRFS's edges read what its start reads, so no second fetch is made; a member's start still reads more."""
    from woof.initial_source import own_start_request
    hints = {"source": "rrfs", "cycle": "2026-12-11T21", "forecast_start_hour": 3,
             "hours": 3, "cadence": 1}
    for source in ("rrfs", "rap13", "hrrr-prs"):
        assert own_start_request({**hints, "source": source}) is None
    member = {**hints, "source": "rrfs-ens", "cycle": "2026-12-11T18", "member": "m002"}
    assert own_start_request(member) == {"source": "rrfs-ens", "cycle": "2026-12-11T18", "hours": 0,
                                         "as_posted": False, "forecast_start_hour": 3, "member": "m002"}
    assert own_start_request({**member, "cycle": "latest"}) is None

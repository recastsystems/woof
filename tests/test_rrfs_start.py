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
    assert get_source_adapter("rrfs-public").packaged_profile == "rrfs-prslev-2dfld-grib2-v1"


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


def test_rrfs_start_carries_the_five_and_rrfs_boundary_rows_carry_water_vapour_only(tmp_path):
    """Both halves together. Breakage: 3.0.15's first start fix put the state
    profile on the adapter row, so every RRFS boundary row also carried
    qc, qr, qi, qs and qg (3.0.14's RRFS boundary carried water vapour only);
    reverting the row alone would again drop the five from the start."""
    for name in ("prslev", "2dfld"):
        (tmp_path / name).touch()
    path = tmp_path / "initial-inputs.json"
    path.write_text(json.dumps({"schema": "gpuwm-initial-source-v1", "source": "rrfs",
                                "input_files": ["prslev", "2dfld"], "supplements": {}}))
    start = json.loads(packaged_authorities(read_initial_inputs(path)["profile"])["mapping"].read_text())
    assert {field for field, _ in HYDRO.values()} <= set(start["fields"])
    boundary_profile = get_source_adapter("rrfs").packaged_profile
    assert boundary_profile == "rrfs-prslev-2dfld-grib2-v1"
    boundary = json.loads(packaged_authorities(boundary_profile)["mapping"].read_text())
    assert not {field for field, _ in HYDRO.values()} & set(boundary["fields"])
    assert source_boundary_species("rrfs") == ()
    # The fetches agree: the start takes 450 + 30 records, the boundary window 225 + 29 per lead.
    window = resolve_request("rrfs", cycle=datetime(2026, 12, 11, 21), hours=3)
    for obj, state in zip(window.objects, record_profile_plan(window, initial_state_profile("rrfs")).objects):
        # A clause may name a record's second index name too (CLMR|CLWMR).
        names = {name for clause in state.record_index["select"] for name in clause[0].split("|")}
        edge = "|".join(clause[0] for clause in obj.record_index["select"])
        for idx_name in HYDRO:
            assert not re.search(rf"(^|\|){idx_name}($|\|)", edge), (obj.role, idx_name)
            if obj.role == "prslev":
                assert idx_name in names, idx_name


def test_a_plain_rrfs_run_starts_from_its_own_first_lead_read_with_the_state_profile():
    """source = rrfs with no initial_source: the start fetch is the boundary run's own
    first lead (same cycle and lead), taken with the state profile records."""
    from woof.initial_source import own_start_request
    hints = {"source": "rrfs", "cycle": "2026-12-11T21", "forecast_start_hour": 3,
             "hours": 3, "cadence": 1}
    assert own_start_request(hints) == {"source": "rrfs", "cycle": "2026-12-11T21", "hours": 0,
                                        "as_posted": False, "forecast_start_hour": 3}
    assert own_start_request({**hints, "cycle": "latest"}) is None
    assert own_start_request({**hints, "source": "hrrr-prs"}) is None

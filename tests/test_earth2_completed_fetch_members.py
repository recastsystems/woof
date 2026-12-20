"""A completed multi-member generated fetch feeds WOOF-ArWen one member to one member.

No weights, network or GPU: receipts and small NetCDF stand-ins only.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tomllib

import pytest

from woof import earth2_fetch_cache as cache, earth2_job, earth2_run
from woof.earth2_door import build_spec


def _producer(tmp_path, *, members, model="fcn3", hours=24, ic="era5", cycle="2024-09-24T12:00:00",
              mode="forecast"):
    netcdf = pytest.importorskip("netCDF4")
    _, row = earth2_run.resolve_model(model)
    first = row.get("members", {}).get("first_seed", 0)
    producer = tmp_path / "producer"
    producer.mkdir(exist_ok=True)
    files = []
    for member in members:
        for lead in range(0, hours + 1, int(row["step_hours"])):
            path = producer / f"m{member:04d}-f{lead:03d}.nc"
            with netcdf.Dataset(path, "w") as frame:
                frame.setncattr("earth2_member", member)
                frame.setncattr("earth2_generation_seed", first + member)
            files.append(dict(path=str(path), member=member, seed=first + member, lead_hours=lead,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    analysis = producer / "donor.nc"
    analysis.write_bytes(b"sealed donor")
    donor = earth2_run.resolve_donor_policy(row, datetime.fromisoformat(cycle), mode=mode)
    receipt = dict(schema="gpuwm-earth2-fetch-v2", source=f"earth2-{model}", model=model,
                   model_row=row, model_table_sha256="producer-table-digest",
                   initial_condition_source=ic, cycle=cycle, hours=hours,
                   forecast_start_hour=0, area=None, members=list(members),
                   profile=donor["profile"],
                   runner=dict(files=files, seeds=[first + m for m in members], seed=first + members[0],
                               weights=[dict(asset="model.pt", sha256="0" * 64, bytes=1)],
                               inference_seconds=1.0),
                   donor=dict(donor, analysis=str(analysis),
                              sha256=hashlib.sha256(analysis.read_bytes()).hexdigest(),
                              supplements={"physical_analysis_surface_data": str(analysis)}))
    (producer / earth2_run.RECEIPT).write_text(json.dumps(receipt))
    (producer / "earth2-request.json").write_text(json.dumps(dict(area=None)))
    return producer, receipt


def test_job_start_source_follows_the_row():
    # Breakage: the job started every row from ERA5, so the AIFS and StormCast rows (and any row
    # trained on another analysis) ran from the wrong start and their own fetches were refused.
    assert build_spec(model="aifs", cycle="2024-09-24T12")["ic_source"] == "ifs"
    assert build_spec(model="fcn3", cycle="2024-09-24T12")["ic_source"] == "era5"
    assert build_spec(model="aifs", cycle="2024-09-24T12", ic_source="era5")["ic_source"] == "era5"


def test_single_job_takes_member_zero_of_an_ensemble_fetch(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_EARTH2_FETCH_CACHE", str(tmp_path / "index"))
    monkeypatch.delenv("WOOF_EARTH2_FETCH_RECEIPTS", raising=False)
    producer, receipt = _producer(tmp_path, members=[0, 1, 2])
    spec = build_spec(model="fcn3", cycle="2024-09-24T12", hours=12, area=[30, -100, 40, -85])
    reused = cache.reuse(spec, tmp_path / "job", producer)
    assert reused["members"] == [0]
    assert [entry["member"] for entry in reused["runner"]["files"]] == [0, 0, 0]
    assert [entry["lead_hours"] for entry in reused["runner"]["files"]] == [0, 6, 12]
    handoff = json.loads((tmp_path / "job/prep-arguments.json").read_text())
    listing = handoff["argv"][handoff["argv"].index("--input-list") + 1]
    assert open(listing).read().splitlines() == reused["forecast"]
    assert not (tmp_path / "job/member-0001").exists()
    # A fetch that holds other members only is refused, never re-run.
    (producer / earth2_run.RECEIPT).write_text(json.dumps(dict(receipt, members=[1, 2])))
    with pytest.raises(ValueError, match="members differs"):
        cache.reuse(spec, tmp_path / "no-zero", producer)


def test_member_reuse_keys_on_the_row_not_the_whole_table(tmp_path):
    producer, receipt = _producer(tmp_path, members=[0, 1], hours=6)
    model_id, row = earth2_run.resolve_model("fcn3")
    common = dict(root=producer, model_id=model_id, row=row, cycle=datetime(2024, 9, 24, 12),
                  hours=6, crop=None, ic_source="era5", forecast_start_hour=0)
    # The producer's table digest differs from the installed table: an identical row reuses.
    reused = earth2_run.reuse_completed(out=tmp_path / "one", members=[1], **common)
    assert reused["members"] == [1] and reused["reuse"]["verified_files"] == 2
    assert reused["model_table_sha256"] == "producer-table-digest"
    handoff = json.loads((tmp_path / "one/prep-arguments.json").read_text())
    assert handoff["member"] == "1"
    # A donor/profile pair the installed table does not declare is not reused.
    (producer / earth2_run.RECEIPT).write_text(json.dumps(dict(receipt, profile="undeclared-profile")))
    assert earth2_run.reuse_completed(out=tmp_path / "two", members=[1], **common) is None
    (producer / earth2_run.RECEIPT).write_text(json.dumps(dict(receipt, model_row=dict(row, step_hours=3))))
    assert earth2_run.reuse_completed(out=tmp_path / "three", members=[1], **common) is None


def test_ensemble_from_completed_fetch_is_one_to_one(tmp_path):
    from woof.ensemble.request import EnsembleRequest
    producer, receipt = _producer(tmp_path, members=[0, 1, 2])
    spec = build_spec(model="fcn3", cycle="2024-09-24T12", hours=2, ensemble=2,
                      area=[30, -100, 40, -85])
    roster = earth2_job.input_roster(spec, producer)
    first = earth2_run.resolve_model("fcn3")[1]["members"]["first_seed"]
    # Breakage: integer members were refused by the ensemble door ("Earth-2 member must be a noise
    # id n0333"); fetch member k is the trajectory drawn from seed first_seed + k.
    assert [t["member"] for t in roster] == [f"n{first:04d}", f"n{first + 1:04d}"]
    from woof.ensemble.recipes import SourceTrajectory
    assert [SourceTrajectory("earth2-fcn3", datetime(2024, 9, 24, 12, tzinfo=timezone.utc), t["member"]).member
            for t in roster] == [t["member"] for t in roster]
    assert all(t["fetch_root"] == str(producer.resolve()) and t["source"] == "earth2-fcn3"
               and t["cycle"] == "2024-09-24T12" for t in roster)
    # The table run_job appends is TOML the ensemble door accepts, with each
    # member's parent seed in its lineage.
    rows = ", ".join("{" + ", ".join(f"{k} = {json.dumps(v)}" for k, v in t.items()) + "}" for t in roster)
    table = tomllib.loads('[ensemble]\nrecipe = "member-roster"\nmembers = 2\ntrajectories = [' + rows + ']\n')
    request = EnsembleRequest.from_mapping(table["ensemble"])
    seeds = [row["noise_seed"] for row in request.provenance]
    assert [row["source_member"] for row in request.provenance] == [t["member"] for t in roster]
    assert seeds == [first, first + 1]
    # No input, or a mixed ensemble: the existing generated-batch route.
    assert earth2_job.input_roster(spec, None) is None
    mixed = build_spec(model="fcn3", cycle="2024-09-24T12", hours=2, mix="fcn3:1,gefs:1",
                       area=[30, -100, 40, -85])
    assert earth2_job.input_roster(mixed, producer) is None
    # An explicit input that cannot serve every member refuses before any run.
    with pytest.raises(ValueError, match=r"missing \[3\]"):
        earth2_job.input_roster(dict(spec, ensemble=dict(members=4, mix=[{"source": "fcn3", "members": 4}])), producer)
    with pytest.raises(ValueError, match="starts from"):
        earth2_job.input_roster(dict(spec, ic_source="gfs"), producer)
    with pytest.raises(ValueError, match="holds cycle"):
        earth2_job.input_roster(dict(spec, cycle="2024-09-25T12:00:00Z"), producer)
    with pytest.raises(ValueError, match="covers leads"):
        earth2_job.input_roster(dict(spec, hours=48), producer)


class _Inline:
    """The staging pool, run in this process (no Rust composition in a unit test)."""
    def __init__(self, max_workers=None, mp_context=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, function, jobs):
        return [function(job) for job in jobs]


def _staged(job):
    from woof import earth2_members
    root, member, seed, profile, donor, threads, model, cycle, paths = job
    return {"id": member, "seed": seed, "forecast": paths[0], "forecasts": [
        {"path": path, "sha256": earth2_members.sha256(path)} for path in paths]}


def test_batch_stages_a_completed_fetch_without_inference(tmp_path, monkeypatch):
    # Breakage: an ensemble always ran the model again for its own batch, so one global
    # ensemble could not feed regional downscales member to member.
    from woof import earth2_members
    producer, receipt = _producer(tmp_path, members=[0, 1, 2], hours=6, mode="auto")
    first = earth2_run.resolve_model("fcn3")[1]["members"]["first_seed"]
    def no(*args, **kwargs):
        raise AssertionError("a completed fetch must not run the model or fetch a donor")
    monkeypatch.setattr(earth2_run, "_donor", no)
    monkeypatch.setattr(earth2_members.subprocess, "run", no)
    monkeypatch.setattr(earth2_members, "ProcessPoolExecutor", _Inline)
    monkeypatch.setattr(earth2_members, "_stage_member", _staged)
    ids = [f"n{first + 1:04d}", f"n{first + 2:04d}"]
    batch = earth2_members.acquire_batch(model="fcn3", cycle=datetime(2024, 9, 24, 12), hours=6,
                                         area=[30, -100, 40, -85], out=tmp_path / "batch",
                                         members=ids, completed=producer)
    assert batch["identity"]["completed_fetch"]["source_members"] == [1, 2]
    assert [m["source_member"] for m in batch["members"]] == [1, 2]
    for member, k in zip(batch["members"], (1, 2)):
        assert [f["path"] for f in member["forecasts"]] == [
            f["path"] for f in receipt["runner"]["files"] if f["member"] == k]
    assert batch["donor"]["analysis"] == receipt["donor"]["analysis"]
    assert not (tmp_path / "batch/earth2-request.json").exists()
    # A seed the fetch never drew, another row, or short leads: refused by name.
    with pytest.raises(ValueError, match="no single member was drawn from seed"):
        earth2_members.acquire_batch(model="fcn3", cycle=datetime(2024, 9, 24, 12), hours=6,
                                     area=[30, -100, 40, -85], out=tmp_path / "b2",
                                     members=[f"n{first + 7:04d}"], completed=producer)
    with pytest.raises(ValueError, match="lacks leads"):
        earth2_members.acquire_batch(model="fcn3", cycle=datetime(2024, 9, 24, 12), hours=12,
                                     area=[30, -100, 40, -85], out=tmp_path / "b3",
                                     members=ids, completed=producer)
    (producer / earth2_run.RECEIPT).write_text(json.dumps(dict(receipt, model_row=dict(receipt["model_row"], step_hours=3))))
    with pytest.raises(ValueError, match="another fcn3 row"):
        earth2_members.acquire_batch(model="fcn3", cycle=datetime(2024, 9, 24, 12), hours=6,
                                     area=[30, -100, 40, -85], out=tmp_path / "b4",
                                     members=ids, completed=producer)


def test_ifs_donor_binds_what_open_data_carries(tmp_path):
    # Breakage: every Earth-2 prep from the IFS donor stopped at "donor lacks requested
    # sea_surface_temperature", then sea_ice_fraction, then snow_water_equivalent: ECMWF open
    # data publishes no SST or ice concentration, and the route's record subset took no sd.
    from woof.source_authorities import packaged_composition, packaged_contributing_mappings
    from woof import fetch_routes
    donor = json.loads((Path(earth2_run.__file__).parent / "authorities" /
                        "rw-wps-earth2-ifs-donor.mapping.json").read_text())
    assert donor["fields"]["sea_surface_temperature"]["derivation"] == "surface-water-temperature-from-skin"
    assert not donor["fields"]["sea_surface_temperature"]["selectors"]
    for profile in ("earth2-pl13-q-ifs-netcdf-v1", "earth2-pl13-rh-ifs-netcdf-v1", "earth2-sparse-r-ifs-netcdf-v1"):
        sources = packaged_composition(profile)["field_sources"]
        assert sources["seaice"]["data_role"] == "seaice_data"
        assert sources["seaice"]["fields"] == ["sea_ice_fraction"]
        assert "sea_ice_fraction" not in sources["physical_analysis_surface"]["fields"]
        assert "seaice_mapping" in packaged_contributing_mappings(profile)
    selects = [entry for row in fetch_routes.route_for("ecmwf-open-data").files
               for entry in (row.record_index or {}).get("select", ()) if entry.get("levtype") == "sfc"]
    assert selects and all("sd" in entry["param"] for entry in selects)
    # The sea-ice role is the route's own donor, beside the analysis, read relative to it.
    analysis = tmp_path / "copied/analysis"
    (analysis / "donor-gfs").mkdir(parents=True)
    (analysis / "ifs.grib2").write_bytes(b"ifs")
    (analysis / "donor-gfs/icec.grib2").write_bytes(b"icec")
    producer = tmp_path / "producer/analysis"
    (analysis / "prep-arguments.json").write_text(json.dumps({"argv": [
        "--input-list", str(producer / "inputs.txt"),
        "--supplement", f"ecmwf_open_data_in_band_surface={producer / 'ifs.grib2'}",
        "--supplement", f"seaice_data={producer / 'donor-gfs/icec.grib2'}"]}))
    roles = earth2_run.donor_supplements(analysis / "ifs.grib2", "earth2-pl13-q-ifs-netcdf-v1")
    assert roles == {"physical_analysis_surface_data": str((analysis / "ifs.grib2").resolve()),
                     "seaice_data": str(analysis / "donor-gfs/icec.grib2")}
    # Other donors bind nothing beyond their analysis: unchanged.
    assert earth2_run.donor_supplements(analysis / "ifs.grib2", "earth2-pl13-q-gfs-netcdf-v1") == {
        "physical_analysis_surface_data": str((analysis / "ifs.grib2").resolve())}
    (analysis / "donor-gfs/icec.grib2").unlink()
    with pytest.raises(ValueError, match="seaice_data is missing"):
        earth2_run.donor_supplements(analysis / "ifs.grib2", "earth2-pl13-q-ifs-netcdf-v1")

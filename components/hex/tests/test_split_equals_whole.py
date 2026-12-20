"""Mutation controls for the real-forecast comparison."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).parent))
try:
    import split_equals_whole as proof
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def words(tmp_path_factory):
    if not all(shutil.which(cmd) for cmd in ("rustc", "ncgen", "nc-config")):
        pytest.skip("needs rustc, ncgen and libnetcdf")
    exe = tmp_path_factory.mktemp("words") / "words"
    subprocess.run(["rustc", "--edition=2021", Path(__file__).with_name("restart_words.rs"),
                    "-o", exe], check=True)
    return exe


def args(**extra):
    return NS(**dict(dict(native=True, start=datetime(2026, 1, 1), hours=2, cut=1, require=[], history_minutes=60,
                          suite="convection_permitting", mode="strict", dt=90, shared_card=False, lts=False),
                     **extra))


def write(file, values="0., 2., 2., 10.", kind="float", name="rain"):
    cdl = (f"netcdf proof {{ dimensions: x=4; variables: {kind} {name}(x); char stamp(x); "
           f'data: {name} = {values}; stamp = "abcd"; }}')
    subprocess.run(["ncgen", "-o", file], text=True, input=cdl, check=True)


def frames(root, hours=range(3)):
    (root / "meta").mkdir(parents=True)
    write(root / "meta/zgrid.nc", name="zgrid")
    for hour in hours:
        for prefix in ("history", "diag"):
            write(root / f"{prefix}.2026-01-01_0{hour}.00.00.nc")
    return root


def test_mutating_diagnostics_and_signed_zero_is_visible(words, tmp_path):
    a, b = frames(tmp_path / "a"), frames(tmp_path / "b")
    result = proof.compare_outputs(words, a, b, args())
    assert result["numeric_values"] == 28 and result["differences"] == 0
    write(b / "diag.2026-01-01_02.00.00.nc", "-0., 2., -5., 12.")
    for mode in ["fast", "strict"]:
        row = proof.compare_outputs(words, a, b, args(mode=mode))
        assert row["differences"] == 3 and row["bound_abs"] == 0
        assert row["variables"]["diag/rain"] == dict(different=3, values=12, max_abs=7)
        assert row["variables"]["history/rain"]["max_abs"] == 0
        assert row["variables"]["diag/stamp"]["values"] == 12


def test_compare_suffix_and_schema(words, tmp_path):
    a, b = frames(tmp_path / "a"), frames(tmp_path / "b", [2])
    assert proof.compare_outputs(words, a, b, args(), True)["numeric_values"] == 12
    with pytest.raises(ValueError, match="expected minutes"):
        proof.compare_outputs(words, a, b, args())
    path = b / "history.2026-01-01_02.00.00.nc"
    for kwargs in [dict(kind="double"), dict(name="new")]:
        write(path, **kwargs)
        with pytest.raises(ValueError, match="cannot compare"):
            proof.compare_outputs(words, a, b, args(), True)
    write(path, "NaNf, 2., 2., 10.")
    assert proof.compare_outputs(words, a, b, args(), True)["variables"]["history/rain"]["max_abs"] == "nonfinite"


def test_even_matching_omissions_and_aliases_fail(words, tmp_path):
    a, b = frames(tmp_path / "a"), frames(tmp_path / "b")
    with pytest.raises(ValueError, match="independent"):
        proof.compare_outputs(words, a, a, args())
    for root in (a, b):
        (root / "diag.2026-01-01_01.00.00.nc").unlink()
    with pytest.raises(ValueError, match="diag.*expected minutes"):
        proof.compare_outputs(words, a, b, args())


def test_route_and_restart_are_checked(tmp_path):
    request = dict(numerics=dict(mode="strict"), dt="90", start="2026-01-01_01:00:00",
                   stop="2026-01-01_02:00:00")
    (tmp_path / "native-physics-request.json").write_text(json.dumps(request))
    run = dict(completed=True, physics=dict(suite="convection_permitting"), steps_completed=40,
               steps_requested=40, clock_offset_seconds=3600,
               samehost=dict(devices=[0, 1], completed=True, ranks=2,
                             steps_completed=[40, 40], owned_cells=[2, 2]))
    (tmp_path / "native-physics-receipt.json").write_text(json.dumps(run))
    assert proof.check_run(tmp_path, args(), 2, True)["offset_seconds"] == 3600
    for params, n, resumed in [(args(lts=True), 2, True), (args(), 3, True), (args(), 2, False),
                               (args(shared_card=True), 2, True), (args(mode="fast"), 2, True)]:
        with pytest.raises(ValueError):
            proof.check_run(tmp_path, params, n, resumed)


@pytest.mark.parametrize("resumed", [False, True])
def test_column_serial_forecast_has_no_nested_schema(tmp_path, resumed):
    # The serial door puts schema on the receipt and driver, and reports
    # the final step of the original schedule even after a restart.
    forecast = dict(steps_requested=80, steps_executed=80, refusal=None,
                    schedule=dict(start_time="2026-01-01_00:00:00", dt_seconds=90),
                    jedi_contract=dict(start_step=40 if resumed else 0,
                                       restart=dict(step=40) if resumed else None))
    receipt = dict(numerics=dict(mode="strict"), status="passed",
                   driver_receipt=dict(status="passed", forecast=forecast))
    params = args(native=False)
    path = tmp_path / "forecast-receipt.json"
    path.write_text(json.dumps(receipt))
    assert proof.check_run(tmp_path, params, 1, resumed)["devices"] == [0]
    forecast["steps_executed"] = 40
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="clock"):
        proof.check_run(tmp_path, params, 1, resumed)


def test_column_suffix_is_a_count_not_the_final_index(tmp_path):
    forecast = dict(schema="mpas-port.samehost-forecast/v1", steps_requested=80, steps_executed=40,
                    devices=[0, 0], restart=dict(step=40))
    receipt = dict(numerics=dict(mode="strict"), status="passed",
                   driver_receipt=dict(status="passed", forecast=forecast))
    params = args(native=False, shared_card=True)
    path = tmp_path / "forecast-receipt.json"
    path.write_text(json.dumps(receipt))
    assert proof.check_run(tmp_path, params, 2, True)["devices"] == [0, 0]
    forecast["steps_executed"] = 80
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="clock"):
        proof.check_run(tmp_path, params, 2, True)
    del forecast["schema"]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="schema"):
        proof.check_run(tmp_path, params, 2, True)


def test_matrix_launches_all_legs(monkeypatch, tmp_path, words):
    calls = []
    monkeypatch.setattr(proof.restart, "run", lambda args, label, cmd: calls.append((args.prefix, label, cmd)))
    monkeypatch.setattr(proof, "check_run", lambda *a: {})
    monkeypatch.setattr(proof, "expected_files", lambda *a: {})
    monkeypatch.setattr(proof, "compare", lambda *a: 0)
    monkeypatch.setattr(proof.restart, "checkpoint", lambda root, *a: root / "seal")
    out = tmp_path / "proof"
    assert proof.main(["--binary", str(words), "--out", str(out), "--start", "2026-01-01",
                       "--suite", "convection_permitting", "--dt", "90", "--cross",
                       "--prefix", "pool {cards} --", "--", "--init", "init.nc"]) == 0
    assert len(calls) == 11
    assert calls[-1][0] == "pool 4 --"
    assert calls[-1][2][-1] == out / "rank-1" / "seal"
    assert calls[-2][2][-1] == out / "rank-4" / "seal"
    assert "0,1,2,3" in calls[-1][2]


def test_storage_scaling_changes_the_field(words, tmp_path):
    a, b = frames(tmp_path / "a"), frames(tmp_path / "b")
    cdl = ('netcdf proof { dimensions: x=4; variables: float rain(x); rain:scale_factor=2.f; '
           'char stamp(x); data: rain=0.,2.,2.,10.; stamp="abcd"; }')
    subprocess.run(["ncgen", "-o", b / "diag.2026-01-01_02.00.00.nc"], text=True, input=cdl, check=True)
    with pytest.raises(ValueError, match="attributes"):
        proof.compare_outputs(words, a, b, args())


def native_classes(root, split):
    root.mkdir()
    request = dict(numerics=dict(mode="strict"), dt="90", start="2026-01-01_00:00:00",
                   stop="2026-01-01_02:00:00")
    (root / "native-physics-request.json").write_text(json.dumps(request))
    rates = [4, 2, 1, 1] if split else [4, 2, 1]
    sizes = [4, 2, 3, 3] if split else [4, 2, 6]
    devices = [0, 1] if split else [0]
    identity = dict(plan_sha256="a"*64, rates_sha256="b"*64, top_rate=4, base_dt=90, n_cells=12, classes=3)
    if split:
        identity.update(blocks=4, blocks_sha256="c"*64)
    launch = dict(completed=True, registers_empty=True, classes=len(rates), blocks=4 if split else None,
                  devices=devices, rank_devices=devices, unit_rates=rates, rates=[4, 2, 1],
                  owned_cells=sizes, checkpoint=dict(class_identity=identity))
    rows = [dict(completed=True, steps_completed=80 // rate,
                 rank_execution=dict(klass=i, rate=rate, owned_cells=sizes[i], steps=80 // rate))
            for i, rate in enumerate(rates)]
    run = dict(completed=True, physics=dict(suite="convection_permitting"), steps_completed=20,
               steps_requested=20, fullstep_lts=launch, class_receipts=rows)
    path = root / "native-physics-receipt.json"
    path.write_text(json.dumps(run))
    return path, run


def test_incomplete_native_class_cannot_pass(tmp_path):
    root = tmp_path / "split"
    path, run = native_classes(root, True)
    assert proof.check_run(root, args(lts=True), 2, False)["rates"] == [1, 2, 4]
    run["class_receipts"][-1]["steps_completed"] -= 1
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="class launch"):
        proof.check_run(root, args(lts=True), 2, False)


@pytest.mark.parametrize("fault", ["duplicate", "lost", "step", "owners", "swapped", "rate_hash", "blocks"])
def test_native_class_identity_matches_whole(tmp_path, monkeypatch, fault):
    whole, split = tmp_path / "whole", tmp_path / "split"
    native_classes(whole, False)
    path, run = native_classes(split, True)
    launch = run["fullstep_lts"]
    rows = run["class_receipts"]
    params = args(lts=True, out=tmp_path)
    monkeypatch.setattr(proof, "compare_outputs", lambda *a: dict(differences=0, numeric_values=1))
    monkeypatch.setattr(proof, "native_calls", lambda *a: {})
    assert proof.compare(params, None, whole, split, 2, False, "good") == 0
    if fault == "duplicate":
        rows[-1] = rows[-2]
    elif fault == "lost":
        del rows[-1]["rank_execution"]
    elif fault == "step":
        rows[-1]["rank_execution"]["steps"] -= 1
    elif fault == "owners":
        launch["owned_cells"][-1] -= 1
        rows[-1]["rank_execution"]["owned_cells"] -= 1
    elif fault == "swapped":
        for i, delta in [(1, -1), (2, 1)]:
            launch["owned_cells"][i] += delta
            rows[i]["rank_execution"]["owned_cells"] += delta
    elif fault == "rate_hash":
        launch["checkpoint"]["class_identity"]["rates_sha256"] = "d"*64
    else:
        launch["blocks"] = 3
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="native class"):
        proof.compare(params, None, whole, split, 2, False, "changed")


@pytest.mark.parametrize("change", [dict(ranks=3), dict(steps_completed=[40, 39]), dict(completed=False),
                                     dict(owned_cells=[0, 4])])
def test_every_fixed_rank_finishes(tmp_path, change):
    request = dict(numerics=dict(mode="strict"), dt="90", start="2026-01-01_01:00:00",
                   stop="2026-01-01_02:00:00")
    (tmp_path / "native-physics-request.json").write_text(json.dumps(request))
    launch = dict(completed=True, ranks=2, devices=[0, 1], steps_completed=[40, 40], owned_cells=[2, 2])
    launch.update(change)
    run = dict(completed=True, physics=dict(suite="convection_permitting"), steps_completed=40,
               steps_requested=40, clock_offset_seconds=3600, samehost=launch)
    (tmp_path / "native-physics-receipt.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="incomplete fixed"):
        proof.check_run(tmp_path, args(), 2, True)


def test_native_alarms_are_compared_to_whole_by_rate(tmp_path):
    def write_calls(name, rate, steps, offset):
        path = tmp_path / name
        rows = [dict(step=i, calls=[dict(itimestep=i + offset, time_seconds=(i + offset - 1)*rate*90,
                                         flags=dict(radiation_sw=i % 2 == 1))]) for i in range(1, steps+1)]
        path.write_text("".join(json.dumps(row)+"\n" for row in rows))
        return path
    whole = tmp_path / "whole"
    other = tmp_path / "split"
    whole.mkdir()
    other.mkdir()
    for root, rates, start in [(whole, [1, 2], 0), (other, [1, 1, 2], 40)]:
        for index, rate in enumerate(rates):
            path = write_calls(root / f"physics-calls.class{index}.jsonl", rate, (80-start)//rate, start//rate)
    control = dict(ranks=1, unit_rates=[1, 2], offset_seconds=0)
    split = dict(ranks=2, unit_rates=[1, 1, 2], offset_seconds=3600)
    assert len(proof.native_calls(whole, other, args(lts=True), control, split)) == 3
    path.write_text(path.read_text().replace("true", "false", 1))
    with pytest.raises(ValueError, match="physics calls"):
        proof.native_calls(whole, other, args(lts=True), control, split)


def test_column_block_cannot_lose_a_step(tmp_path):
    entries = [dict(rate=r, card=i, block=i, steps=80//r, step_seconds=90*r, owned_columns=8,
                    radiation=4, cumulus=80//r, surface_pbl=80//r,
                    radiation_times_seconds=[0, 1800, 3600, 5400]) for i, r in enumerate([1, 2])]
    lts = dict(devices=[0, 1], registers_empty_at_end=True, block_physics=entries, rates_sha256="x")
    run = dict(schema="gpuwm-hex.fullstep-lts-forecast/v2", steps_requested=80, steps_executed=80,
               fullstep_lts=lts)
    path = tmp_path / "forecast-receipt.json"
    params = args(native=False, lts=True)
    for correct in [True, False]:
        receipt = dict(numerics=dict(mode="strict"), status="passed",
                       driver_receipt=dict(status="passed", forecast=run))
        path.write_text(json.dumps(receipt))
        if correct:
            assert proof.check_run(tmp_path, params, 2, False)["rates"] == [1, 2]
            entries[-1]["steps"] -= 1
        else:
            with pytest.raises(ValueError, match="incomplete LTS"):
                proof.check_run(tmp_path, params, 2, False)


@pytest.mark.parametrize("fault", ["alarm", "clock", "rank", "index"])
def test_column_samehost_cannot_skip_rank_alarms(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(proof, "column_diagnostics", lambda *a: {})
    whole, split = tmp_path / "whole", tmp_path / "split"
    whole.mkdir()
    split.mkdir()
    params = args(native=False, dt=1800, out=tmp_path)
    monkeypatch.setattr(proof, "compare_outputs", lambda *a: {"differences": 0, "numeric_values": 1, "variables": {}})
    monkeypatch.setattr(proof, "check_run", lambda path, *a: dict(
        rates=[], cadence={}, offset_seconds=0 if path == whole else 3600))

    def record(i):
        return dict(backend=dict(arwen_step_index=i, start_time_seconds=(i-1)*1800,
                                 end_time_seconds=i*1800, cadence=dict(radiation_ran=i % 2 == 1)),
                    recovery=dict(time_seconds=i*1800))

    (whole / "step-receipts.jsonl").write_text("".join(
        json.dumps(dict(step=i, **record(i))) + "\n" for i in range(1, 5)))
    rows = [dict(step=i, ranks=[record(i), record(i)]) for i in (3, 4)]
    last = rows[-1]
    path = split / "forecast-receipt.json"

    def compare():
        path.write_text(json.dumps(dict(driver_receipt=dict(forecast=dict(step_receipts=rows)))))
        return proof.compare(params, None, whole, split, 2, True, "test")

    assert compare() == 0
    if fault == "alarm":
        last["ranks"][1]["backend"]["cadence"]["radiation_ran"] = True
    elif fault == "clock":
        last["ranks"][1]["recovery"]["time_seconds"] -= 1800
    elif fault == "rank":
        last["ranks"].pop()
    else:
        last["step"] = 3
    with pytest.raises(ValueError, match="column"):
        compare()


def test_both_grids_missing_is_not_a_match(tmp_path, words):
    a, b = frames(tmp_path / "a"), frames(tmp_path / "b")
    for root in (a, b):
        (root / "meta/zgrid.nc").unlink()
    with pytest.raises(ValueError, match="zgrid"):
        proof.compare_outputs(words, a, b, args())


def test_missing_serial_ledger_fails(tmp_path, monkeypatch):
    def receipt(*a):
        return dict(rates=[], cadence={}, offset_seconds=3600)

    monkeypatch.setattr(proof, "check_run", receipt)
    monkeypatch.setattr(proof, "compare_outputs", lambda *a: dict(differences=0, numeric_values=1, variables={}))
    with pytest.raises(ValueError, match="step-receipts"):
        proof.compare(args(native=False, out=tmp_path), None, tmp_path / "a", tmp_path / "b", 1, True, "proof")


@pytest.mark.parametrize("fault", ["duplicate", "short", "wrong_rate"])
def test_column_blocks_on_repeated_devices(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(proof, "column_diagnostics", lambda *a: {})
    params = args(native=False, lts=True, shared_card=True, out=tmp_path)
    monkeypatch.setattr(proof, "compare_outputs", lambda *a: dict(differences=0, numeric_values=1, variables={}))

    def unit(rate, columns, **extra):
        return dict(rate=rate, steps=80//rate, step_seconds=90*rate, owned_columns=columns,
                    radiation=4, cumulus=80//rate, surface_pbl=80//rate,
                    radiation_times_seconds=[0, 1800, 3600, 5400], **extra)

    def save(root, **data):
        root.mkdir(exist_ok=True)
        lts = dict(rates_sha256="x", registers_empty_at_end=True, **data)
        run = dict(steps_requested=80, steps_executed=80, fullstep_lts=lts)
        receipt = dict(numerics=dict(mode="strict"), status="passed",
                       driver_receipt=dict(status="passed", forecast=run))
        (root / "forecast-receipt.json").write_text(json.dumps(receipt))

    whole, split = tmp_path / "whole", tmp_path / "split"
    save(whole, class_physics=[unit(1, 12), unit(2, 8)])
    blocks = [unit(1, 6, block=0, card=0), unit(1, 6, block=1, card=0), unit(2, 8, block=2, card=0)]

    def compare():
        save(split, devices=[0, 0], block_physics=blocks)
        return proof.compare(params, None, whole, split, 2, False, "proof")

    assert compare() == 0
    if fault == "duplicate":
        blocks[1]["block"] = 0
    elif fault == "short":
        blocks.pop(1)
        blocks[-1]["block"] = 1
    else:
        blocks[1]["owned_columns"] -= 1
        blocks[2]["owned_columns"] += 1
    with pytest.raises(ValueError, match="LTS|column"):
        compare()


def health(step, mass):
    return dict(step=step, dry_mass_kg=mass, finite=True, rho_min=1., exner_min=1.,
                theta_m_min=250., theta_m_max=300., vertical_velocity_abs_max=6.,
                qv_min=0., qv_max=0.02, hydrometeor_min=0.)


@pytest.mark.parametrize("fault", ["mass", "signed", "nonfinite", "rank", "clock", "tracer", "missing"])
def test_column_diagnostics_cover_every_step(tmp_path, monkeypatch, fault):
    lts = fault in ("tracer", "missing")
    params = args(native=False, dt=900, lts=lts, out=tmp_path)
    whole, split = tmp_path / "whole", tmp_path / "split"
    whole.mkdir()
    split.mkdir()
    monkeypatch.setattr(proof, "compare_outputs", lambda *a: dict(differences=0, numeric_values=1,
                                                                   variables={}))
    monkeypatch.setattr(proof, "check_run", lambda path, *a: dict(
        rates=[1, 2] if lts else [], unit_rates=([1, 2] if path == whole else [1, 2, 2]) if lts else [],
        cadence={}, offset_seconds=0 if path == whole else 3600))
    monkeypatch.setattr(proof, "column_rank_calls", lambda *a: dict())
    a = dict(step_health=[health(i, 10.) for i in range(1, 9)])
    b = dict(health=[[health(i, 4.), health(i, 6.)] for i in range(5, 9)])
    if lts:
        a["step_health"] = [[health(i, 1.), health(i, 9.)] for i in (2, 4, 6, 8)]
        b["step_health"] = [[health(i, 1.), health(i, 3.), health(i, 6.)] for i in (6, 8)]
        totals = [dict(step=i, seconds=i*900, dry_mass=10., rho_theta=3000., tracer_mass=[1., 2.])
                  for i in (0, 4, 8)]
        a["fullstep_lts"] = dict(dry_mass_series=totals)
        b["fullstep_lts"] = dict(dry_mass_series=json.loads(json.dumps(totals[1:])))

    def compare():
        for directory, run in ((whole, a), (split, b)):
            (directory / "forecast-receipt.json").write_text(json.dumps(dict(
                driver_receipt=dict(forecast=run))))
        return proof.compare(params, None, whole, split, 2, True, "diagnostics")

    assert compare() == 0
    if fault == "mass":
        b["health"][1][1]["dry_mass_kg"] += 1.
    elif fault == "signed":
        for rank in b["health"][0]:
            rank["hydrometeor_min"] = -0.
    elif fault == "nonfinite":
        b["health"][0][1]["qv_max"] = float("nan")
    elif fault == "rank":
        b["health"][1].pop()
    elif fault == "clock":
        b["health"][1][1]["step"] = 7
    elif fault == "tracer":
        b["fullstep_lts"]["dry_mass_series"][0]["tracer_mass"][1] += .125
    else:
        b["fullstep_lts"]["dry_mass_series"].pop()
    if fault in ("mass", "signed", "tracer"):
        assert compare() == 1
        result = json.loads((tmp_path / "diagnostics.json").read_text())
        key, maximum = {"mass": ("health/dry_mass_kg", 1.), "signed": ("health/hydrometeor_min", 0.),
                        "tracer": ("totals/tracer_mass[1]", .125)}[fault]
        assert result["variables"][key]["max_abs"] == maximum
    else:
        with pytest.raises(ValueError, match="column"):
            compare()

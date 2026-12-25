# SPDX-License-Identifier: Apache-2.0
"""The WOOF-ArWen route's DA-cycling restart inserts an analysis only where it changed its background (correct mode).

THE BREAKAGE THIS PREVENTS (hillclimb edit restart proof, 18 Dec 2026, 60 km gfs_v17, 24 h, restart at 12 h): a
``--da-analysis`` restart recoupled every column (rho_zz -> rho -> rho_zz, theta_m -> theta -> theta_m), so an
analysis equal to its background did not continue its own forecast: six hours later its MSLP differed from the
straight run by up to 4.0 hPa, while a plain resume from the same checkpoint was byte-identical.  Since 1353d4718 a
checkpoint written at an instant whose background file the run also wrote names that background (path and SHA-256);
a correct-mode restart from it compares the analysis with that background bit for bit and keeps the checkpoint's own
words in every column and edge the analysis did not change (cycling_v842.keep_unchanged).  Exact mode still
recouples every column, as MPAS-A does.  The same commit's two hillclimb edit halves are here too: an edited start
carries its start's records, and a restart set draws products after the restart hour only.

The real ``execute_forecast`` runs on host actors: through its step loop (the checkpoint and background it writes)
or up to the device-stack build (the restart, whose state is what that build is handed).  The background and the
analysis are real contract files, written and read by ``woof.hex.jedi_contract``.  Only the card-side recouple
(``jedi_contract.recouple_da_cycling``, which needs the prepared mesh, vertical grid and reference state) is
replaced, by host words that differ from the carried words in every word, as the round trip moves them.  No card,
no network.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import json
import pickle
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex import jedi_contract as jc
from woof.hex.checkpoint_io import write_checkpoint
from woof.hex.driver import DrySavedDiagnostics
from woof.hex.drivers import run_cuda_v841_forecast as forecast
from woof.hex.state import PrognosticState
from test_forecast_door import (_namespace, _registry, _proven_architecture,  # noqa: F401 (autouse fixtures)
                               _reference_card, _satisfied_seam_pin)
from test_jedi_contract import _tiny_fields, _tiny_init

N_CELLS, N_EDGES, N_LEVELS = 7, 19, 3
NAMES = tuple(jc.DEFAULT_SCALAR_NAMES)
DT = float(forecast.DT_SECONDS)
VALID = datetime(2026, 10, 3, 15)               # the tiny init's and background's instant: step 2 of the schedule
START = VALID - timedelta(seconds=2 * DT)
CELL_FIELDS = ("rho", "rho_theta", "rho_w", "scalars")
SAVED_FIELDS = ("theta_m", "exner", "density_perturbation", "rho_theta_perturbation", "pressure_perturbation",
                "normal_velocity", "vertical_velocity")
EDGE_FIELDS = ("rho_u", "normal_velocity")
# cellsOnEdge, 0-based, -1 past a boundary
CELLS_ON_EDGE = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 0], [0, 2], [1, 3], [2, 4], [3, 5],
                          [4, 6], [5, 0], [6, 1], [0, 3], [1, 4], [2, 5], [2, -1], [6, -1]], np.int64)
MESH = NS(arrays={"cellsOnEdge": CELLS_ON_EDGE})
INSERTED = "analysis inserted where it changed its background; carried words elsewhere (correct mode)"
RECOUPLED = "every column recoupled (MPAS-A DA cycling)"


# ------------------------------------------------------------------------------------------------ host actors
class _CPUArrays:
    """Stands in for cupy (as tests/test_late_health_pipeline.py does)."""

    ndarray = np.ndarray
    array = staticmethod(np.array)
    asarray = staticmethod(np.asarray)
    asnumpy = staticmethod(np.asarray)
    cuda = NS(runtime=NS(is_hip=False))


@dataclass(frozen=True)
class _StepReceipt:
    step: int


class _Built(Exception):
    """The device stack's build was reached; its keyword arguments ride along."""


class _Stopped(Exception):
    """The step loop was ended at a chosen step."""


def _schedule(steps=4, every=2, first=2):
    return forecast.build_schedule(hours=steps * DT / 3600.0, history_every_minutes=every * DT / 60.0,
                                   start_text=START.strftime("%Y-%m-%d_%H:%M:%S"),
                                   history_from_minutes=first * DT / 60.0)


def _valid(step):
    return (START + timedelta(seconds=step * DT)).strftime("%Y-%m-%d_%H:%M:%S")


def _carried(step, seed=1):
    r = np.random.default_rng(seed)

    def words(*shape):
        return r.random(shape, np.float32) + np.float32(0.25)
    state = PrognosticState(rho=words(N_LEVELS, N_CELLS), rho_theta=words(N_LEVELS, N_CELLS),
                            rho_u=words(N_LEVELS, N_EDGES), rho_w=words(N_LEVELS + 1, N_CELLS),
                            scalars=words(len(NAMES), N_LEVELS, N_CELLS), time_seconds=step * DT)
    saved = DrySavedDiagnostics(**{name: words(N_LEVELS, N_EDGES) if name == "normal_velocity" else
                                   words(N_LEVELS + 1, N_CELLS) if name == "vertical_velocity" else
                                   words(N_LEVELS, N_CELLS) for name in SAVED_FIELDS})
    return state, saved


def _recoupled(state, saved):
    """What the round trip hands back: every word moved."""
    return (PrognosticState(**{name: getattr(state, name) + np.float32(0.5) for name in ("rho_u", *CELL_FIELDS)},
                            time_seconds=state.time_seconds),
            replace(saved, **{name: getattr(saved, name) + np.float32(0.5) for name in SAVED_FIELDS}))


def _payload(step, valid_time):
    """A checkpoint payload as download_forecast_checkpoint forms it, on host words."""
    state, saved = _carried(step)
    return {"schema": forecast.CHECKPOINT_SCHEMA, "step": int(step), "label": valid_time.replace(":", "."),
            "valid_time": valid_time, "dt_seconds": DT, "n_cells": N_CELLS, "n_edges": N_EDGES, "state": state,
            "saved_diagnostics": saved, "backend_state": {"seam": {"arrays": {}, "scalars": {}}}, "stochastic": None, "gf_dynamics_tendencies": None,
            "atmosphere_fingerprint": {"step": int(step)}, "backend_fingerprint": {}}


def _write_background(path, init, valid):
    fields, provenance, _ = _tiny_fields(n_cells=N_CELLS, n_edges=N_EDGES, n_levels=N_LEVELS)
    return jc.write_background(path, fields=fields, provenance=provenance, valid=valid, n_cells=N_CELLS,
                               n_edges=N_EDGES, n_levels=N_LEVELS, soil_levels=9, scalar_names=NAMES,
                               identity_path=init)


def _arm_host(monkeypatch):
    """The card-side seams execute_forecast passes before its device stack."""
    from woof.hex import cuda_backend
    monkeypatch.setitem(sys.modules, "cupy", _CPUArrays)
    monkeypatch.setattr(forecast, "_pin_for_run", lambda *args: {})
    monkeypatch.setattr(cuda_backend, "require_cuda", lambda **kwargs: NS(compute=(12, 0), as_dict=lambda: {}))
    monkeypatch.setattr(cuda_backend, "KernelCache", lambda **kwargs: object())
    monkeypatch.setattr(forecast.proof, "gpu_memory_admission", lambda *args, **kwargs: {})
    monkeypatch.setattr(forecast.time_ledger, "emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(forecast, "N_CELLS", N_CELLS)
    monkeypatch.setattr(forecast, "N_EDGES", N_EDGES)
    monkeypatch.setattr(forecast, "N_LEVELS", N_LEVELS)
    monkeypatch.setenv("WOOF_HEX_CUDA_GRAPHS", "0")
    jc.forget_prefetched()


def run_loop(monkeypatch, out, cycling, schedule, *, stop_at, write_background):
    """The real step loop of execute_forecast on host actors, ended at the start of step ``stop_at``."""
    from woof.hex import cuda_column_order_v841, cuda_driver_lts
    _arm_host(monkeypatch)
    out.mkdir(parents=True, exist_ok=True)
    driver = NS(atmosphere=NS(state=NS(time_seconds=0.0), saved=NS()), cache=object(),
                config=NS(config_dynamics_split_steps=1))
    stack = {"driver": driver, "backend": NS(restart_state=lambda: {"seam": {"arrays": {}, "scalars": {}}}), "physics_geometry": None,
             "prep_geometry": None, "f000_surface_diagnostics": None}
    monkeypatch.setattr(forecast.proof, "_construct_device_stack", lambda **kwargs: stack)
    monkeypatch.setattr(cuda_driver_lts, "attach_local_timestep", lambda *args, **kwargs: None)
    monkeypatch.setattr(cuda_column_order_v841, "attach_column_order", lambda *args, **kwargs: None)
    monkeypatch.setattr(forecast.proof, "_static_output_fields", lambda host: {})
    monkeypatch.setattr(forecast.proof, "_previous_surface_updates", lambda *args: {})
    monkeypatch.setattr(forecast.history_writer, "open_writer", lambda *args: None)
    monkeypatch.setattr(forecast.proof, "require_arwen_v2_surface_execution", lambda *args, **kwargs: {})

    def install(stack, cp):
        def numeric(atmosphere, flag):
            driver._step_gate_envelope = (atmosphere, {})
            return 0
        driver.final_validation_reader = numeric

    def execute(**kwargs):
        step = int(round(driver.atmosphere.state.time_seconds / DT)) + 1
        if step == stop_at:
            raise _Stopped(step)
        endpoint = NS(state=NS(time_seconds=step * DT), saved=NS())
        driver.final_validation_reader(endpoint, None)
        driver.atmosphere = endpoint
        return NS(committed=NS(receipt=_StepReceipt(step), surface_updates={}), dynamics_tendencies=None,
                  backend_receipt={}, clamp_d2h=NS(as_dict=dict), recovery=NS(receipt=dict))

    monkeypatch.setattr(forecast, "install_step_gate_batch", install)
    monkeypatch.setattr(forecast, "step_health_gate", lambda *args, **kwargs: {})
    monkeypatch.setattr(forecast.proof, "execute_composite_step", execute)
    # The history frame's capture, gate and file are the proof module's (not what these tests are about).
    monkeypatch.setattr(forecast.proof, "capture_snapshot", lambda **kwargs: {"arrays": {}, "receipt": {}})
    monkeypatch.setattr(forecast.proof, "physical_snapshot_gate", lambda *args, **kwargs: {})
    monkeypatch.setattr(forecast.proof, "_snapshot_hash_projection", lambda snapshot: {})
    monkeypatch.setattr(forecast, "_snapshot_q2_hash", lambda snapshot: None)
    monkeypatch.setattr(forecast.proof, "write_snapshot_netcdf", lambda path, snapshot, static: {"path": str(path)})
    monkeypatch.setattr(forecast, "_init_fallback_fields", lambda path: {})
    monkeypatch.setattr(forecast, "write_jedi_background", write_background)
    monkeypatch.setattr(forecast, "download_forecast_checkpoint",
                        lambda stack, *, step, label, valid_time, dynamics_tendencies: _payload(step, valid_time))
    host = {"scalar_names": NAMES, "surface_accumulators": (), "prepared": NS(mesh=None)}
    with pytest.raises(_Stopped):
        forecast.execute_forecast(host=host, schedule=schedule, cache_root=out / "cache", output_root=out,
                                  arwen_checkout=out, source_receipt={}, authority_receipt={}, fingerprint_every=0,
                                  cycling=cycling, required_free_bytes=1)


def restart(monkeypatch, tmp_path, checkpoint, analysis, init, *, mode):
    """execute_forecast's DA-cycling restart from ``checkpoint`` with ``analysis``, up to the device-stack build.

    Returns (carried, recoupled, handed, receipt): the checkpoint's words, the recouple's words, what the device
    stack was handed, and the DA-cycling receipt."""
    _arm_host(monkeypatch)
    with open(checkpoint, "rb") as stream:
        carried = pickle.load(stream)
    words = _recoupled(carried["state"], carried["saved_diagnostics"])
    receipt: dict = {}

    def recouple(path, **kwargs):
        assert Path(path) == Path(analysis) and kwargs["expected_valid_time"] == carried["valid_time"]
        assert tuple(kwargs["scalar_names"]) == NAMES
        state, saved = _recoupled(carried["state"], carried["saved_diagnostics"])
        return state, saved, receipt

    def build(**kwargs):
        raise _Built(kwargs)

    monkeypatch.setattr(jc, "recouple_da_cycling", recouple)
    monkeypatch.setattr(forecast.proof, "_construct_device_stack", build)
    args = NS(checkpoint_hours=(), jedi_background=False, background_hours=(), restart_from=Path(checkpoint),
              da_analysis=Path(analysis), jedi_soil_levels=9, physics_mode=mode)
    schedule = _schedule()
    cycling = forecast.cycling_options(args, schedule, init)
    host = {"scalar_names": NAMES, "surface_accumulators": (),
            "prepared": NS(mesh=MESH, vertical=None, terrain_metrics=None, reference=None)}
    out = tmp_path / "restart"
    out.mkdir(exist_ok=True)
    with pytest.raises(_Built) as built:
        forecast.execute_forecast(host=host, schedule=schedule, cache_root=tmp_path / "cache", output_root=out,
                                  arwen_checkout=tmp_path, source_receipt={}, authority_receipt={},
                                  fingerprint_every=0, cycling=cycling, required_free_bytes=1)
    handed = built.value.args[0]
    return carried, words, (handed["state"], handed["saved_diagnostics"]), receipt


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _words(state, saved, name):
    return getattr(saved if name in SAVED_FIELDS else state, name)


ALL_FIELDS = ("rho_u", *CELL_FIELDS, *SAVED_FIELDS)


@pytest.fixture
def files(tmp_path):
    """A tiny init, the background the run wrote at the analysis instant, and a checkpoint that names it."""
    init = _tiny_init(tmp_path / "init.nc", n_cells=N_CELLS, n_edges=N_EDGES)
    background = _write_background(tmp_path / "mpasout.nc", init, VALID)
    payload = _payload(2, _valid(2))
    payload["da_background"] = {"path": str(Path(background.path).resolve()), "sha256": background.sha256}
    checkpoint = tmp_path / "checkpoint.pkl"
    write_checkpoint(checkpoint, payload)
    return NS(init=init, background=Path(background.path), checkpoint=checkpoint)


def _analysis_from(background, path, *, cell=None, edge=None):
    """The background copied as the analysis; theta in ``cell`` and u on ``edge`` changed when named."""
    from netCDF4 import Dataset
    shutil.copyfile(background, path)
    if cell is not None or edge is not None:
        with Dataset(path, "r+") as dataset:
            if cell is not None:
                dataset.variables["theta"][0, cell, 1] = dataset.variables["theta"][0, cell, 1] + 1.0
            if edge is not None:
                dataset.variables["u"][0, edge, 0] = dataset.variables["u"][0, edge, 0] + 1.0
    return path


# ------------------------------------------------------------------------------------------------ the checkpoint
def test_a_checkpoint_names_the_background_the_run_wrote_at_its_instant(monkeypatch, tmp_path):
    init = _tiny_init(tmp_path / "init.nc", n_cells=N_CELLS, n_edges=N_EDGES)
    out = tmp_path / "out"
    written = []

    def write_background(*, output_root, label, valid_time, init_path, **kwargs):
        record = _write_background(output_root / f"mpasout.{label}.nc", init_path,
                                   datetime.strptime(valid_time, "%Y-%m-%d_%H:%M:%S"))
        written.append(label)
        return {"path": record.path, "bytes": record.bytes, "sha256": record.sha256, "receipt": record.receipt_path}

    # A frame at step 2 (background and checkpoint) and a checkpoint at step 3, between frames, with no background.
    args = NS(checkpoint_hours=(2 * DT / 3600.0, 3 * DT / 3600.0), jedi_background=True, background_hours=(),
              restart_from=None, da_analysis=None, jedi_soil_levels=9, physics_mode="correct")
    schedule = _schedule()
    run_loop(monkeypatch, out, forecast.cycling_options(args, schedule, init), schedule, stop_at=4,
             write_background=write_background)
    label = _valid(2).replace(":", ".")
    assert written == [label]
    background = out / f"mpasout.{label}.nc"
    with open(out / f"checkpoint.{label}.pkl", "rb") as stream:
        at_frame = pickle.load(stream)
    assert at_frame["da_background"] == {"path": str(background.resolve()), "sha256": jc._sha256_file(background)}
    with open(out / f"checkpoint.{_valid(3).replace(':', '.')}.pkl", "rb") as stream:
        between = pickle.load(stream)
    assert "da_background" not in between            # no background was written at step 3

    # The run's own files restart: an analysis equal to the background it wrote continues the carried words.
    analysis = _analysis_from(background, tmp_path / "analysis.nc")
    carried, _, (state, saved), receipt = restart(monkeypatch, tmp_path, out / f"checkpoint.{label}.pkl", analysis,
                                                  init, mode="correct")
    for name in ALL_FIELDS:
        assert _same(_words(state, saved, name), _words(carried["state"], carried["saved_diagnostics"], name)), name
    assert receipt["insert"]["rule"] == INSERTED and receipt["insert"]["background"] == str(background.resolve())


# ------------------------------------------------------------------------------------------------ the restart
def test_correct_mode_keeps_the_carried_words_where_the_analysis_equals_its_background(monkeypatch, tmp_path, files):
    analysis = _analysis_from(files.background, tmp_path / "analysis.nc")
    carried, recoupled, (state, saved), receipt = restart(monkeypatch, tmp_path, files.checkpoint, analysis,
                                                          files.init, mode="correct")
    for name in ALL_FIELDS:
        kept = _words(state, saved, name)
        assert _same(kept, _words(carried["state"], carried["saved_diagnostics"], name)), name
        assert not np.any(kept == _words(*recoupled, name)), name     # the recouple moved every word
    insert = receipt["insert"]
    assert insert["rule"] == INSERTED
    assert insert["background"] == str(files.background.resolve())
    assert insert["background_sha256"] == jc._sha256_file(files.background)
    assert (insert["cells_changed"], insert["cells"], insert["edges_changed"], insert["edges"]) == (0, 7, 0, 19)
    assert insert["species_compared"] == list(NAMES)


def test_correct_mode_inserts_the_analysis_where_it_changed_its_background(monkeypatch, tmp_path, files):
    changed_cell, changed_edge = 2, 0
    analysis = _analysis_from(files.background, tmp_path / "analysis.nc", cell=changed_cell, edge=changed_edge)
    carried, recoupled, (state, saved), receipt = restart(monkeypatch, tmp_path, files.checkpoint, analysis,
                                                          files.init, mode="correct")
    cells = np.zeros(N_CELLS, bool)
    cells[changed_cell] = True
    # An edge takes the analysis where its u changed or either of its cells did (rho_u is u times the edge's rho).
    edges = np.array([changed_cell in pair for pair in CELLS_ON_EDGE.tolist()])
    edges[changed_edge] = True
    assert not np.isin(changed_edge, np.nonzero(CELLS_ON_EDGE == changed_cell)[0])
    for name in ALL_FIELDS:
        got = _words(state, saved, name)
        old = _words(carried["state"], carried["saved_diagnostics"], name)
        new = _words(*recoupled, name)
        mask = edges if name in EDGE_FIELDS else cells
        assert _same(got[..., mask], new[..., mask]), name
        assert _same(got[..., ~mask], old[..., ~mask]), name
    insert = receipt["insert"]
    assert insert["rule"] == INSERTED
    assert (insert["cells_changed"], insert["edges_changed"]) == (1, int(edges.sum()))


def test_exact_mode_recouples_every_column(monkeypatch, tmp_path, files):
    analysis = _analysis_from(files.background, tmp_path / "analysis.nc")
    # Exact mode never reads the background: one that changed since the checkpoint is not refused.
    files.background.write_bytes(files.background.read_bytes() + b"\0")
    _, recoupled, (state, saved), receipt = restart(monkeypatch, tmp_path, files.checkpoint, analysis, files.init,
                                                    mode="exact")
    for name in ALL_FIELDS:
        assert _same(_words(state, saved, name), _words(*recoupled, name)), name
    assert receipt["insert"] == {"rule": RECOUPLED, "background": None}


def test_a_background_that_changed_since_the_checkpoint_is_refused_by_name(monkeypatch, tmp_path, files):
    analysis = _analysis_from(files.background, tmp_path / "analysis.nc")
    files.background.write_bytes(files.background.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="names the background .* which changed since it was written"):
        restart(monkeypatch, tmp_path, files.checkpoint, analysis, files.init, mode="correct")


def test_a_checkpoint_naming_no_background_recouples_every_column(monkeypatch, tmp_path, files):
    # A checkpoint written where the run wrote no background (or by a run before 1353d4718) names none: correct
    # mode then has nothing to compare against and recouples every column, and says so.
    with open(files.checkpoint, "rb") as stream:
        payload = pickle.load(stream)
    del payload["da_background"]
    bare = tmp_path / "bare.pkl"
    write_checkpoint(bare, payload)
    analysis = _analysis_from(files.background, tmp_path / "analysis.nc")
    _, recoupled, (state, saved), receipt = restart(monkeypatch, tmp_path, bare, analysis, files.init,
                                                    mode="correct")
    for name in ALL_FIELDS:
        assert _same(_words(state, saved, name), _words(*recoupled, name)), name
    assert receipt["insert"] == {"rule": RECOUPLED, "background": None}


def test_correct_mode_is_what_turns_the_insert_on(tmp_path):
    schedule = _schedule()
    base = dict(checkpoint_hours=(), jedi_background=False, background_hours=(), restart_from=tmp_path / "c.pkl",
                da_analysis=tmp_path / "a.nc", jedi_soil_levels=9)
    assert forecast.cycling_options(NS(**base, physics_mode="correct"), schedule, tmp_path)["insert_changed"] is True
    assert forecast.cycling_options(NS(**base, physics_mode="exact"), schedule, tmp_path)["insert_changed"] is False
    assert forecast.cycling_options(NS(**base), schedule, tmp_path)["insert_changed"] is False


def test_the_door_default_reaches_the_driver_as_correct_mode(tmp_path):
    """On by default: the door's default request hands the driver --physics-mode correct, which turns it on."""
    from woof.hex import forecast_door as door
    restart_file, analysis = tmp_path / "restart.pkl", tmp_path / "analysis.nc"
    restart_file.write_bytes(b"checkpoint")
    analysis.write_bytes(b"analysis")
    args = _namespace(tmp_path, restart_from=restart_file, da_analysis=analysis)
    argv = door.build_driver_argv(door.resolve_request(args, registry=_registry()))
    parsed = forecast.parse_args([*argv, "--cache-root", str(tmp_path / "cache"), "--output", str(tmp_path / "o")])
    assert parsed.physics_mode == "correct"
    schedule = _schedule()
    assert forecast.cycling_options(parsed, schedule, Path(parsed.init))["insert_changed"] is True


# ------------------------------------------------------------------------------------------------ hillclimb edit
def test_an_edited_start_carries_its_starts_records(tmp_path):
    """THE BREAKAGE THIS PREVENTS (60/15 km edit proof, 18 Dec 2026): every edited gfs_v17 member stopped before its
    first step: "the gfs_v17 start needs the GFS analysis this init was made from; init-source-receipt.json is
    absent"."""
    from woof.hex.hillclimb import edit as door
    from woof.hex.hillclimb.edit_spec import CONTROL
    base = tmp_path / "base"
    base.mkdir()
    init = base / "init.nc"
    init.write_bytes(b"init")
    (base / "init-source-receipt.json").write_text(json.dumps({"analysis": "gfs.t12z.atmanl.nc"}))
    (base / "prep-receipt.json").write_text("{}")
    (base / "notes.txt").write_text("not a record")
    members = [{"name": "warm", "edits": []}, {"name": "aside", "edits": []}]
    rows = {CONTROL: {}, "warm": {}, "aside": {}}

    def member_dir(name):
        folder = tmp_path / "members" / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def apply(member, state_in, state_out, grid):
        Path(state_out).write_bytes(b"edited")
        # "aside" stands for a member whose start is not the edited file at the member's own folder
        start = state_out if member["name"] == "warm" else tmp_path / "elsewhere.nc"
        rows[member["name"]].setdefault("paths", {})["start"] = str(start)

    run = NS(base={"init": str(init)}, rows=rows, spec={"members": members}, _member_dir=member_dir, _apply=apply,
             save=lambda: None)
    door.EditSetRun._start_edits(run)
    warm = tmp_path / "members" / "warm"
    assert json.loads((warm / "init-source-receipt.json").read_text()) == {"analysis": "gfs.t12z.atmanl.nc"}
    assert (warm / "prep-receipt.json").is_file() and not (warm / "notes.txt").exists()
    assert not list((tmp_path / "members" / "aside").glob("*.json"))
    assert rows[CONTROL]["paths"] == {"start": str(init)}


def test_a_restart_set_draws_products_after_the_restart_hour_only():
    """The members' histories begin after restart_at, so no product is drawn at it or at restart_at + 1 h."""
    from woof.hex.hillclimb.edit_products import product_leads
    spec = {"products": {"every_hours": 6}, "base": {"hours": 24}}
    hourly = [float(h) for h in range(25)]
    assert product_leads(spec, hourly, 12.0) == [18.0, 24.0]
    assert product_leads(spec, hourly, 0.0) == [6.0, 12.0, 18.0, 24.0]
    # Leads are matched after rounding, so a lead that arrives as 0.1 * 3 is still the 0.3 h frame.
    spec = {"products": {"every_hours": 0.1}, "base": {"hours": 0.3}}
    assert product_leads(spec, [0.1, 0.2, 0.1 * 3], 0.1) == [0.2, 0.3]

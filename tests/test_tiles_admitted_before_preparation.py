"""A forecast whose tiles the host cannot store is refused before it prepares.

THE BREAKAGE THIS PREVENTS: ``woof run --met-em`` and ``--wrfinput`` asked
the tile planner in the forecast stage. A suite whose host store did not fit
was interpolated and written first, and then stopped.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import metem_forecast, wrfinput_forecast
from woof.core import streaming
from woof.prepared_domain_tree_forecast import admit_tiles_before_preparing
from tilestream.autoplan import Machine

GIB = 2**30


def _experiment(mode=None):
    """The packaged 3 km HRRR suite on 800 x 600 x 49."""
    from woof.experiment import load_experiment
    exp = load_experiment(
        Path(__file__).parents[1] / "configs" / "hrrr_prs_3km_demo.toml")
    root = exp.domains[0]
    exp = replace(exp, domains=(
        replace(root, run=replace(root.run, nx=800, ny=600)),))
    if mode is None:
        return exp
    return replace(exp, tiles=streaming.StreamingOptions(mode=mode, store="host"))


def _machine(monkeypatch, *, card, host):
    machine = Machine(vram_bytes=int(card * GIB), host_bytes=int(host * GIB))
    monkeypatch.setattr(streaming, "cold_planning_machine", lambda exp: machine)
    monkeypatch.setattr(streaming, "cold_admission_machine",
                        lambda *args, **kwargs: machine)


def _admit(exp, initialization_type=metem_forecast.MetemInitialization):
    admit_tiles_before_preparing(
        exp, door="met_em", initialization_type=initialization_type,
        boundary_interval_seconds=3600, forcing_intervals=6)


def _cost(exp):
    """The resident envelope and the host store, in GiB."""
    from woof.core.preflight import estimate_experiment
    from tilestream.autoplan import footprint_for
    run = exp.root.run
    envelope = estimate_experiment(
        exp, forcing_interval_seconds=3600, forcing_intervals=6).peak_envelope_bytes
    store = footprint_for(run).store_bytes_per_cell * run.nx * run.ny * run.nz
    return envelope / GIB, store / GIB


@pytest.mark.parametrize("mode", ["on", None])
def test_a_store_the_host_cannot_hold_is_refused_with_its_sizes(monkeypatch, mode):
    exp = _experiment(mode)
    envelope, store = _cost(exp)
    _machine(monkeypatch, card=0.8 * envelope, host=0.5 * store)
    with pytest.raises(ValueError, match="before anything was prepared") as refused:
        _admit(exp)
    assert "GiB" in str(refused.value) and "host" in str(refused.value)


def test_the_advice_names_what_the_door_s_user_can_change(monkeypatch):
    """Breakage (3.0.18, 3.0.19): the door's own tile budget, the free memory
    less what the run keeps on the card, was quoted as "the declared [tiles]
    vram_budget_bytes". The user was told to raise it, by the wrong amount, and
    ``--wrfinput`` has no such setting."""
    exp = _experiment()
    envelope, store = _cost(exp)
    card = 0.8 * envelope
    _machine(monkeypatch, card=card, host=0.5 * store)
    with pytest.raises(ValueError, match="before anything was prepared") as refused:
        _admit(exp)
    text = str(refused.value)
    assert "vram_budget_bytes" not in text and "declared" not in text
    assert f"Resident it needs {envelope:.2f} GiB and the card has {card:.2f} GiB free" in text
    # What the run needs free, never an amount to free: this card has no more.
    assert f"run it on a card with at least {envelope:.2f} GiB free" in text
    more = float(re.search(r"pin at least ([0-9.]+) GiB more host memory", text)[1])
    held, allowed = map(float, re.search(
        r"store alone is ([0-9.]+) GiB .* only ([0-9.]+) GiB may be pinned", text).groups())
    assert more == pytest.approx(held - allowed, abs=0.02)


def test_a_budget_the_config_declares_is_still_named(monkeypatch):
    exp = _experiment()
    envelope, store = _cost(exp)
    budget = int(0.5 * envelope * GIB)
    exp = replace(exp, tiles=streaming.StreamingOptions(
        mode="auto", store="host", vram_budget_bytes=budget))
    _machine(monkeypatch, card=0.8 * envelope, host=0.5 * store)
    with pytest.raises(ValueError, match="before anything was prepared") as refused:
        _admit(exp)
    assert (f"the declared [tiles] vram_budget_bytes of {budget / GIB:.2f} GiB"
            in str(refused.value))


@pytest.mark.parametrize("mode,card,host", [
    ("on", 0.8, 8.0), (None, 0.8, 8.0), (None, 1.2, 0.5)])
def test_a_forecast_that_fits_is_admitted(monkeypatch, capsys, mode, card, host):
    """Tiles in a host that holds them, and a resident forecast on any host."""
    exp = _experiment(mode)
    envelope, store = _cost(exp)
    _machine(monkeypatch, card=card * envelope, host=host * store)
    _admit(exp)
    # The forecast stage announces the road; the early question is silent.
    assert "streams" not in capsys.readouterr().out


def test_an_unread_card_is_left_to_the_forecast(monkeypatch):
    monkeypatch.setattr(streaming, "cold_admission_machine",
                        lambda *args, **kwargs: None)
    _admit(_experiment())


@pytest.mark.parametrize("counts", [None, {1: 7}])
def test_urban_building_energy_is_asked_with_the_columns_the_door_read(monkeypatch, counts):
    """BEP+BEM holds the dearest store of any suite, 2,019 B/cell. Without a
    count the planner keeps its every-column bound, as the forecast stage does."""
    exp = _experiment("on")
    root = exp.domains[0]
    exp = replace(exp, domains=(replace(root, run=replace(
        root.run, sf_urban_physics=3, bl_pbl_physics=2, sf_sfclay_physics=2,
        sf_surface_physics=2)),))
    _, store = _cost(exp)
    asked = []
    real = streaming.cold_tree_streaming_decision
    monkeypatch.setattr(
        "woof.prepared_domain_tree_forecast.cold_tree_streaming_decision",
        lambda *args, **kw: asked.append(kw["urban_columns"]) or real(*args, **kw))
    _machine(monkeypatch, card=200, host=0.5 * store)
    with pytest.raises(ValueError, match="before anything was prepared"):
        admit_tiles_before_preparing(
            exp, door="met_em", initialization_type=metem_forecast.MetemInitialization,
            boundary_interval_seconds=3600, forcing_intervals=6, urban_columns=counts)
    assert asked == [counts]


def test_the_met_em_door_counts_urban_columns_off_its_first_file(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "met_em.d01.2014-02-15_00_00_00.nc"
    with netCDF4.Dataset(path, "w") as dataset:
        for name, size in (("Time", 1), ("south_north", 3), ("west_east", 4)):
            dataset.createDimension(name, size)
        plane = dataset.createVariable("LU_INDEX", "f4", ("Time", "south_north", "west_east"))
        plane[:] = 10
        plane[0, 1, 1:] = 13

    def counted(option):
        run = replace(_experiment().root.run, nx=4, ny=3, sf_urban_physics=option)
        return metem_forecast.metem_urban_columns(SimpleNamespace(
            experiment=SimpleNamespace(domains=(SimpleNamespace(grid_id=1, run=run),)),
            paths={1: (path,)}, metadata={1: SimpleNamespace(
                global_attributes={"MMINLU": "MODIFIED_IGBP_MODIS_NOAH"})}))

    assert counted(3) == {1: 3}
    assert counted(1) is None


def test_the_met_em_door_stops_before_it_writes(tmp_path, monkeypatch):
    from test_metem_memory_advisory import _case
    run = _case(tmp_path, monkeypatch, device_low=False, host_low=False)
    run.metadata[1].global_attributes["FLAG_QC"] = 1
    run.metadata[1].variables["QC"] = run.metadata[1].variables["TT"]
    asked = {}
    monkeypatch.setattr(
        "woof.prepared_domain_tree_forecast.admit_tiles_before_preparing",
        lambda exp, **kw: asked.update(kw) or (_ for _ in ()).throw(
            ValueError("the host is short")))
    with pytest.raises(ValueError, match="the host is short"):
        metem_forecast.prepare_metem_run(
            run, tmp_path / "prepared",
            admit_forecast=metem_forecast.admit_metem_forecast)
    assert not (tmp_path / "prepared").exists()
    assert asked["boundary_species"] == ("qc",)
    assert asked["forcing_intervals"] == len(run.paths[1]) - 1


def test_both_doors_ask_before_they_prepare():
    for door, name in ((metem_forecast.run_metem_forecast, "admit_metem_forecast"),
                       (wrfinput_forecast.run_wrf_forecast, "admit_wrf_forecast")):
        assert f"admit_forecast={name}" in inspect.getsource(door)


def test_every_land_scheme_passes_plan_review():
    """Pleim-Xiu was refused from every source: it had no soil start."""
    from woof.config import (LAND_SURFACE_SCHEMES, experiment_preparation_refusals,
                              validate_experiment_preparation)
    assert 7 in LAND_SURFACE_SCHEMES
    for scheme in LAND_SURFACE_SCHEMES:
        run = SimpleNamespace(mp_physics=8, sf_surface_physics=scheme)
        exp = SimpleNamespace(domains=(SimpleNamespace(grid_id=1, run=run),))
        assert tuple(experiment_preparation_refusals(exp)) == ()
        validate_experiment_preparation(exp)


@pytest.mark.parametrize("pbl,field,levels", [
    (2, "tke_myj", 3), (4, "tke_myj", 3), (17, "keps_tke", 3),
    (12, "tke_pbl", 3), (9, "tke_pbl", 4)])
def test_the_cam_schemes_read_the_boundary_layers_own_tke(pbl, field, levels):
    """GBM's mass-level column stopped CAMMGMP at the first step, and QNSE's
    and K-epsilon's never reached it."""
    pytest.importorskip("cupy")
    from woof.core.cam5_runtime import tke_on_faces
    fields = {"tke_pbl": np.zeros((4, 2, 2), np.float32)}
    fields[field] = np.arange(levels * 4, dtype=np.float32).reshape(levels, 2, 2) + 1
    driver = SimpleNamespace(fields=fields, _cam_workspace=SimpleNamespace(
        array=lambda name, shape, dtype: np.full(shape, np.nan, dtype)))
    faces = tke_on_faces(driver, SimpleNamespace(bl_pbl_physics=pbl, nz=3))
    assert faces.shape == (4, 2, 2)
    np.testing.assert_array_equal(faces[:levels], fields[field])
    if levels == 3:
        assert not faces[3].any()

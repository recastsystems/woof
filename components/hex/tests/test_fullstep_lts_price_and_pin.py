"""The full-step LTS shadow: its plan price from its own measured runs, and its driver pin read before any preparation.

Breakages they prevent (woof hex 0.7.0 candidate, 29 Nov 2026):
- price: the plan priced ``--fullstep-local-timestep`` as the fixed step, whose GFS cold-start curve below its
  smallest run is one 96 GB run's ratio carried to every size, so a 32 GB card was asked 23,720 MiB for the
  14,088-cell 240 -> 60 km globe that peaked at 3,416 MiB, and smaller cards refused or queued it;
- pin: the shadow read its pin of ``cuda_driver.py`` only when the forecast built its driver on a card, so a broken
  install passed the whole CPU plan, built the mesh, static and init, and refused only then.
"""
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from woof.hex import card_fit, cuda_fullstep_lts_shadow as shadow, device_admission, mesh_plan_door, mesh_point  # noqa: E402
from woof.hex.cli import build_parser  # noqa: E402
from woof.hex.errors import MpasPortError  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex"
AEROSOL = dict(suite="convection_permitting", route="mpas", profile="hrrr-like-aerosol")


@pytest.fixture(autouse=True)
def fast_numerics(monkeypatch):
    # The runs were measured with the default numerics; the test tier runs strict (tests/conftest.py).
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv(numerics.ENV, "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")


def price(cells, card="rtx-5090", lts="shadow", **physics):
    return card_fit.predict(cells, card=mesh_point.resolve_card(card), levels=55, dt_seconds=225.0, hours=1,
                            fullstep_lts=lts, **(physics or AEROSOL))


# ---- the price -------------------------------------------------------------------------------------------------

def test_the_rehearsal_lts_globe_is_priced_from_its_own_runs_not_the_fixed_step_curve():
    # The rehearsal's lts row: 240 km background, 60 km over 800 km, 14,088 predicted cells, the GFS recipe.
    fixed = price(14088, lts=None)
    lts = price(14088)
    # The fixed step is priced from its own measured runs too (tests/test_fixed_step_price.py); its curve price was
    # 23,720 MiB, which the old code asked the shadow as well.
    assert price(14088, lts="active")["required_free_mib"] == pytest.approx(23719.73, abs=0.01)
    assert lts["required_free_mib"] < 9000
    # ... and never under what the forecast door asks at its start (rank_requirements, 7,919 MiB measured at start)
    assert lts["required_free_mib"] >= card_fit.admission_required_mib(
        device_admission.KNOWN_CARDS["32gib-170sm"], 14088, 55, "convection_permitting") - 0.001
    assert lts["fits"] and lts["fullstep_lts"]["fixed_step_price"]["required_free_mib"] == pytest.approx(
        fixed["required_free_mib"], abs=0.01)
    # A 16 GB card (15,300 MiB a lease at most) admits it.
    assert price(14088, card="rtx-5070-ti")["required_free_mib"] < 15300


@pytest.mark.parametrize("row", [row for row in card_fit.FULLSTEP_LTS_RUNS if row["status"] == "complete"],
                         ids=lambda row: row["id"])
def test_never_under_a_measured_run(row):
    # On its own card class, and on every smaller card with no run of its own nearer above it at that size.
    physics = dict(route=row["route"], suite=row["suite"], profile=row.get("profile"))
    capacity = card_fit.row_capacity_mib(row)
    for card, (key, _generator, nameplate) in mesh_point.CARD_ALIASES.items():
        nearer = [other for other in card_fit.FULLSTEP_LTS_RUNS
                  if other["cells"] == row["cells"] and other["route"] == row["route"]
                  and nameplate <= card_fit.row_capacity_mib(other) < capacity]
        if nameplate > capacity or nearer:
            continue
        fit = card_fit.predict(row["cells"], card=mesh_point.resolve_card(card), levels=row["levels"],
                               dt_seconds=225.0, hours=1, fullstep_lts="shadow", **physics)
        floor = row["peak_process_vram_mib"] * (1 + card_fit.WHOLE_RUN_MARGIN)
        assert fit["required_free_mib"] >= floor - 1e-6, card
        assert fit["predicted_peak_mib"] >= floor - 1e-6, card
    assert any(key == row["card"] for key, _g, _n in mesh_point.CARD_ALIASES.values())


def test_more_cells_never_cost_less():
    last = 0.0
    for cells in range(10000, 260001, 5000):
        now = price(cells)["whole_run_floor"]["floor_mib"]
        assert now >= last - 1e-6, cells
        last = now


@pytest.mark.parametrize("cells,profile,required", [
    (14088, "hrrr-like-aerosol", 23719.73), (124859, "hrrr-like-aerosol", 36591.6), (119691, None, 15418.8),
    (163842, None, 18822.0), (286530, "hrrr-like-aerosol", 81696.6)])
def test_the_fixed_step_price_is_unchanged(cells, profile, required):
    # With --fullstep-lts-mode active (other executors) the plan is the whole-run curve's, as before: the values of
    # cc0e8e064.  Without the shadow the plain suite keeps that price; the GFS recipe on this card is priced from the
    # fixed step's own measured runs (tests/test_fixed_step_price.py), its curve price kept in the receipt.
    physics = dict(AEROSOL, profile=profile)
    fixed = price(cells, lts=None, **physics)
    assert price(cells, lts="active", **physics)["required_free_mib"] == pytest.approx(required, abs=0.1)
    if profile is None:
        assert fixed["required_free_mib"] == pytest.approx(required, abs=0.1)
    else:
        assert fixed["fixed_step_runs"]["curve_price"]["required_free_mib"] == pytest.approx(required, abs=0.1)
    assert "fullstep_lts" not in fixed


def test_a_card_larger_than_every_run_and_an_unmeasured_level_count_keep_the_fixed_step_price():
    big = mesh_point.resolve_card("rtx-pro-6000")
    assert all(card_fit.row_capacity_mib(row) < big["nameplate_mib"] for row in card_fit.FULLSTEP_LTS_RUNS)
    assert price(14088, card="rtx-pro-6000") == price(14088, card="rtx-pro-6000", lts=None)
    deep = dict(card=mesh_point.resolve_card("rtx-5090"), levels=127, dt_seconds=225.0, hours=1, **AEROSOL)
    assert card_fit.predict(14088, fullstep_lts="shadow", **deep) == card_fit.predict(14088, **deep)


def test_the_global_plan_prices_the_shadow_it_will_run(tmp_path, monkeypatch):
    from woof.hex.swath import sizing
    monkeypatch.setattr("woof.hex.engines.resolve", lambda *a: Path("/engine"))
    monkeypatch.setattr(sizing, "dry_run", lambda *a, **k: {"predicted_cells": 14088})
    out = tmp_path / "plan.json"
    request = build_parser().parse_args([
        "mesh-plan", "--global-mesh", "--card", "rtx-5090", "--point", "41.5,-93.0", "--background-km", "240",
        "--fine-dx-m", "60000", "--radius-km", "800", "--forecast-arg=--fullstep-local-timestep",
        "--out", str(out)])
    assert mesh_plan_door.run_global_mesh(request) == 0
    import json
    fit = json.loads(out.read_text())["prediction_before_generation"]
    assert fit["fullstep_lts"]["mode"] == "shadow"
    assert fit["required_free_mib"] < 9000
    assert fit["by_cards"][0]["required_free_mib"] == fit["required_free_mib"]


# ---- the pin ---------------------------------------------------------------------------------------------------

@pytest.fixture
def tampered(tmp_path, monkeypatch):
    """A broken install: the driver source the forecast would build its driver from is not the audited one."""
    path = tmp_path / "cuda_driver.py"
    shutil.copyfile(SRC / "cuda_driver.py", path)
    with path.open("a") as stream:
        stream.write("\n# edited\n")
    monkeypatch.setattr(shadow, "installed_driver_path", lambda: path)
    return path


def plan_args(tmp_path, *extra):
    return build_parser().parse_args([
        "mesh-plan", "--global-mesh", "--card", "rtx-5090", "--point", "41.5,-93.0", "--background-km", "240",
        "--fine-dx-m", "60000", "--radius-km", "800", "--out-dir", str(tmp_path / "run"), *extra])


@pytest.mark.parametrize("extra", [
    ("--forecast-arg=--fullstep-local-timestep",),
    ("--generate", "--run", "--source", "gfs", "--cycle", "2026-11-25T12", "--hours", "1",
     "--history-every-minutes", "60", "--forecast-arg=--fullstep-local-timestep"),
    ("--physics-suite", "arwen_mpas_column", "--forecast-arg=--fullstep-local-timestep",
     "--forecast-arg=--fullstep-lts-mode=shadow"),
])
def test_the_plan_refuses_a_broken_install_before_any_preparation(tmp_path, monkeypatch, tampered, extra):
    from woof.hex.swath import sizing
    monkeypatch.setattr("woof.hex.engines.resolve", lambda *a: Path("/engine"))
    monkeypatch.setattr(sizing, "dry_run", lambda *a, **k: pytest.fail("the plan sized a run it could not start"))
    monkeypatch.setattr(card_fit, "run_stage", lambda *a, **k: pytest.fail("the plan prepared a run it could not start"))
    monkeypatch.setattr(card_fit, "start_stage", lambda *a, **k: pytest.fail("the plan fetched for a run it could not start"))
    with pytest.raises(MpasPortError, match=r"native driver source [0-9a-f]{64} changed") as refused:
        mesh_plan_door.run_global_mesh(plan_args(tmp_path, *extra))
    assert str(tampered) in str(refused.value) and "Nothing was prepared" in str(refused.value)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("extra", [
    (),  # no LTS
    ("--forecast-arg=--fullstep-local-timestep", "--forecast-arg=--fullstep-lts-mode", "--forecast-arg=active"),
    ("--forecast-arg=--fullstep-local-timestep", "--forecast-arg=--fullstep-lts-max-rate=1"),
    ("--forecast-arg=--fullstep-local-timestep", "--forecast-arg=--no-fullstep-local-timestep"),
])
def test_the_plan_reads_the_pin_only_where_the_shadow_runs(tmp_path, monkeypatch, tampered, extra):
    from woof.hex.swath import sizing
    monkeypatch.setattr("woof.hex.engines.resolve", lambda *a: Path("/engine"))
    monkeypatch.setattr(sizing, "dry_run", lambda *a, **k: {"predicted_cells": 14088})
    assert mesh_plan_door.run_global_mesh(plan_args(tmp_path, *extra)) == 0


def test_the_shipped_install_passes(tmp_path, monkeypatch):
    assert shadow.installed_driver_path().resolve() == (SRC / "cuda_driver.py").resolve()
    assert shadow.installed_driver_refusal() is None
    from woof.hex.swath import sizing
    monkeypatch.setattr("woof.hex.engines.resolve", lambda *a: Path("/engine"))
    monkeypatch.setattr(sizing, "dry_run", lambda *a, **k: {"predicted_cells": 14088})
    assert mesh_plan_door.run_global_mesh(plan_args(tmp_path, "--forecast-arg=--fullstep-local-timestep")) == 0


def _grid(path, spacings):
    """A ring of cells with the given edge lengths (metres): one MPAS-like grid file the census reads."""
    from netCDF4 import Dataset
    n = len(spacings)
    with Dataset(path, "w") as data:
        data.createDimension("nCells", n)
        data.createDimension("nEdges", n)
        data.createDimension("TWO", 2)
        data.createVariable("dcEdge", "f8", ("nEdges",))[:] = spacings
        data.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = [[i + 1, (i + 1) % n + 1] for i in range(n)]
    return path


def test_the_forecast_door_refuses_before_its_preparation(tmp_path, tampered):
    from woof.hex import forecast_door
    from woof.hex.fullstep_lts_dispatch import shadow_start_refusal
    graded = _grid(tmp_path / "graded.nc", [60000.0, 60000.0, 240000.0, 240000.0])
    uniform = _grid(tmp_path / "uniform.nc", [60000.0, 61000.0, 60500.0, 60000.0])
    run = dict(fullstep_local_timestep=True, fullstep_lts_mode=None, fullstep_lts_max_rate=None,
               fullstep_lts_buffer_rings=None, local_timestep=False, samehost_devices=None, init=None)
    # The MPAS suite route: its LTS refusal is read before the admission, the step binding and the preparation.
    said = forecast_door.mpas_suite_lts_refusal(SimpleNamespace(**run, grid=str(graded)), environ={})
    assert said is not None and "native driver source" in said and str(tampered) in said
    assert forecast_door.mpas_suite_lts_refusal(SimpleNamespace(**run, grid=str(uniform)), environ={}) is None
    assert forecast_door.mpas_suite_lts_refusal(SimpleNamespace(**dict(run, fullstep_lts_mode="active"),
                                                                grid=str(graded)), environ={}) is None
    # The ArWen route's request (resolve_request) reads the same helper with the request's grid.
    assert "native driver source" in shadow_start_refusal(grid=graded)
    assert shadow_start_refusal(grid=uniform) is None
    assert shadow_start_refusal(mode="active", grid=graded) is None
    text = (SRC / "forecast_door.py").read_text(encoding="utf-8")
    assert text.count("shadow_start_refusal(") == 2


def test_the_forecast_start_check_stays(tmp_path):
    # The observer still refuses a driver whose class comes from a source that is not the audited one.
    import importlib.util
    module_path = tmp_path / "edited_driver.py"
    module_path.write_text("class Driver:\n    cp = None\n")
    spec = importlib.util.spec_from_file_location("edited_driver", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["edited_driver"] = module
    try:
        spec.loader.exec_module(module)
        with pytest.raises(ValueError, match=r"native driver source [0-9a-f]{64} changed"):
            shadow.FullStepShadow(module.Driver(), dt=225.0, global_cell_ids=[1])
    finally:
        sys.modules.pop("edited_driver", None)

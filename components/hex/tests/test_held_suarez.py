"""The named suite and mesh door must select the same column physics."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_named_suite_has_thermal_and_rk_momentum():
    woof = pytest.importorskip('woof')
    pytest.importorskip('cupy')  # woof.core.mpas_column_suite imports the CuPy microphysics module
    from woof.hex.physics_suites import resolve_physics
    from woof.core.mpas_column_suite import column_physics_plan
    selected = resolve_physics('held_suarez', {}, mesh='x1.40962',
        engine_checkout=Path(woof.__file__).resolve().parent.parent)
    assert selected.convection == 'off'
    plan = column_physics_plan(selected.engine_physics)
    assert plan.config.ra_lw_physics == 31
    assert plan.config.ra_sw_physics == 0
    assert plan.config.cu_physics == 0
    assert plan.identity['rk_momentum'] == 'held-suarez-edge-v1'


@pytest.mark.parametrize('argument,expected', [([], 'auto'),
    (['--convection', 'off'], 'off'), (['--convection=off'], 'off')])
def test_mesh_binding_receives_the_forecasts_convection(tmp_path, monkeypatch,
                                                        argument, expected):
    path = Path(__file__).parents[1] / 'tools/run_cuda_v841_forecast_mesh.py'
    spec = importlib.util.spec_from_file_location('held_suarez_mesh_door_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured = {}
    def bind(*args, **kwargs):
        captured.update(kwargs)
        return {}
    binding = SimpleNamespace(MESH_BINDINGS={}, bind_mesh=bind)
    forecast = SimpleNamespace(proof=object())
    monkeypatch.setattr(module, '_load',
        lambda name, path: binding if name == 'mpas_mesh_binding' else forecast)
    assert module.main(['--repo', str(tmp_path), '--mesh', 'x1.40962',
        '--dt', '300', '--verify-only', '--', '--grid', 'grid.nc',
        '--static', 'static.nc', *argument]) == 0
    assert captured['convection'] == expected


@pytest.mark.parametrize("stray", [None, "sfclay", "ysu", "noah"])
def test_forcing_only_cadence_checks_disabled_stack_counters(stray):
    from woof.hex import pbl_cadence
    from woof.hex.drivers.run_cuda_v841_forecast import _physics_cadence_proof
    counts = dict(sfclay=0, ysu=0, noah=0, radiation=3)
    if stray is not None:
        counts[stray] = 1
    receipts = [{"backend": {"cadence": {
        "surface_pbl_enabled": False, "surface_pbl_ran": False,
        "radiation_ran": True, "call_counts": counts}}} for _ in range(3)]
    decision = pbl_cadence.pbl_cadence_decision(dt_seconds=300., requested="auto")
    result = _physics_cadence_proof(decision, receipts, 3)
    assert result["surface_pbl_calls_expected"] == 0
    assert result["surface_pbl_steps_held"] == 0
    assert result["surface_pbl_steps_disabled"] == 3
    assert result["consistent"] == (stray is None)


def test_held_suarez_start_takes_noahs_soil_with_no_land_surface_row():
    """The suite's land-surface row ("off") names no scheme and its microphysics ("off") no declared species row: the
    start is resolved as the forecast door resolves the suite, with Noah's soil (which it does not read) and the
    engine's own species row."""
    pytest.importorskip('woof')
    from woof.hex.init_physics import init_selection
    selection = init_selection("held_suarez", None)
    assert selection["land_surface"] == "noah"
    assert selection["scalar_names"] == ("qv", "qc", "qr")
    assert selection["choices"]["config_microp_scheme"] == "off"
    assert init_selection("held_suarez", "ruc")["land_surface"] == "ruc"


def test_a_mesh_with_soil_levels_binds_a_selection_with_no_land_surface():
    """Land off binds soil width 0 and reads no soil; a mesh carrying four levels binds.  A land surface whose soil
    width differs from the mesh's is still refused."""
    from types import SimpleNamespace
    from woof.hex.drivers import mpas_mesh_binding as binding
    mesh = binding.MESH_BINDINGS["x1.40962"]
    assert mesh.n_soil_levels == 4

    def proof(soil):
        return SimpleNamespace(N_SOIL_LEVELS=soil, N_LEVELS=mesh.n_levels, N_INTERFACES=mesh.n_interfaces)

    binding._admit_vertical_dimensions(proof(0), mesh)
    binding._admit_vertical_dimensions(proof(4), mesh)
    with pytest.raises(binding.MeshBindingMismatch, match="column physics requires 9"):
        binding._admit_vertical_dimensions(proof(9), mesh)


def _declared_rows(node):
    if isinstance(node, dict):
        if "config_sfclayer_scheme" in node:
            yield node
        for value in node.values():
            yield from _declared_rows(value)
    elif isinstance(node, list):
        for value in node:
            yield from _declared_rows(value)


def test_frames_after_the_start_leave_out_the_fields_no_scheme_computes():
    """THE BREAKAGE (a 1 h held_suarez run on a 3 km region and on a 120 km globe, 21 Dec 2026): with no surface layer
    and no boundary layer the engine exports their fields at the allocated zeros, so every frame after the start held a
    2 m temperature of 0 K and a calm 10 m wind everywhere, drawn as maps of -273 C and as soundings from 0 K."""
    import json

    from woof.hex.drivers import run_cuda_v841_forecast as forecast
    table = Path(forecast.__file__).parents[1] / "data" / "profiles" / "mpas-physics-suites.v1.json"
    rows = list(_declared_rows(json.loads(table.read_text())))
    held = next(row for row in rows if row.get("config_radt_lw_scheme") == "held_suarez")
    assert set(forecast.fields_no_scheme_computes(SimpleNamespace(selectors=held))) == {
        "t2", "q2", "th2", "u10", "v10", "ust", "znt", "pblh"}
    computed = [row for row in rows if row["config_sfclayer_scheme"] != "off" and row.get("config_pbl_scheme") != "off"]
    assert computed and all(forecast.fields_no_scheme_computes(SimpleNamespace(selectors=row)) == () for row in computed)
    assert forecast.fields_no_scheme_computes(None) == ()


def test_a_run_on_several_cards_leaves_out_what_one_card_leaves_out():
    """THE BREAKAGE (21 Dec 2026): the same-host ranks and the rate classes wrote a held_suarez frame's 2 m and 10 m
    fields at the engine's allocated zeros after the start, the parcels formed from them and a strongest 10 m wind of
    zeros, where the same run on one card wrote none of them."""
    import inspect
    import json
    import re

    from woof.hex import physics_suites, wind_max
    from woof.hex.drivers import run_cuda_v841_forecast as one_card
    from woof.hex.drivers import samehost_forecast_v841 as ranks
    table = Path(physics_suites.__file__).parent / "data" / "profiles" / "mpas-physics-suites.v1.json"
    held = SimpleNamespace(selectors=next(row for row in _declared_rows(json.loads(table.read_text()))
                                          if row.get("config_radt_lw_scheme") == "held_suarez"))
    assert physics_suites.fields_left_out(held, 0) == ()
    assert set(physics_suites.fields_left_out(held, 120)) == {"t2", "q2", "th2", "u10", "v10", "ust", "znt", "pblh"}
    stack = {}
    wind_max.attach_rank(stack, None, initial=True, physics=held)
    assert stack["wind_max"] is None and wind_max.rank_history_arrays(stack, lead_seconds=3600.0) == {}
    # One rule for every route that writes a frame: one card, the same-host ranks, and the rate classes (which capture
    # through the ranks' _capture_rank).
    assert "fields_left_out(" in inspect.getsource(one_card.execute_forecast)
    assert "fields_left_out(" in inspect.getsource(ranks._capture_rank_arrays)
    sources = Path(physics_suites.__file__).parent
    attaches = [(path.name, text[match.end():match.end() + 200].split(")\n")[0])
                for path in sources.rglob("*.py") for text in [path.read_text()]
                for match in re.finditer(r"wind_max\.attach_rank\(", text)]
    assert len(attaches) >= 3 and all("physics=" in call for _, call in attaches), attaches

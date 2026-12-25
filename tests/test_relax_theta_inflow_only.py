"""``relax_theta_inflow_only``: theta relaxed toward the forcing frames on inflow cells only (experimental).

Read with ``lbc_outflow = "forcing"`` only: the default outflow edge (tests/test_lateral_outflow.py) replaces it.
Off (the default) is WRF's relaxation zone, absent from every identity; on is a fast-numerics option,
refused under strict numerics, carried by the composed one-pass kernel only (the sealed ordinary
``lbc_state`` unit keeps WRF's bytes).
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest


def _config():
    from woof.config import RunConfig
    return RunConfig(nx=24, ny=20, nz=6, dx=3000., dy=3000., ztop=12000.,
                     dt=15., run_seconds=3600., moist=True, specified=True,
                     spec_zone=1, relax_zone=4, spec_bdy_width=5)


def test_off_by_default_and_absent_from_identity_until_selected():
    from woof.io.restart import configuration_echo
    cfg = _config()
    assert cfg.relax_theta_inflow_only is False
    assert "relax_theta_inflow_only" not in configuration_echo(cfg)
    assert configuration_echo(replace(cfg, relax_theta_inflow_only=True))[
        "relax_theta_inflow_only"] is True


def test_a_fast_numerics_boolean(monkeypatch):
    from woof import numerics
    from woof.config import ConfigurationRefused, validate_relax_theta_inflow_only
    cfg = _config()
    with pytest.raises(ConfigurationRefused, match="must be a boolean"):
        validate_relax_theta_inflow_only(replace(cfg, relax_theta_inflow_only="true"))
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    validate_relax_theta_inflow_only(cfg)          # off: WRF's zone in any numerics
    with pytest.raises(ConfigurationRefused, match="fast-numerics option"):
        validate_relax_theta_inflow_only(replace(cfg, relax_theta_inflow_only=True))
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    validate_relax_theta_inflow_only(replace(cfg, relax_theta_inflow_only=True))


def test_validated_with_the_run_and_spelled_by_the_route_tables():
    import inspect
    from woof import config, hrrr_route_inputs
    from woof.ingest.prepared_cache import PREPARATION_INERT_RUN_FIELDS
    assert "validate_relax_theta_inflow_only(cfg)" in inspect.getsource(config.validate_run_config)
    assert "run.relax_theta_inflow_only" in PREPARATION_INERT_RUN_FIELDS
    assert "relax_theta_inflow_only" in inspect.getsource(hrrr_route_inputs)


def test_the_key_adds_no_kernel_text():
    """Named breakage: an opt-in that moved a kernel unit's text or a compiler file would move first-run
    packs, pins and the rounding inventory for every run, the key off included.  The rule is array
    operations in lateral_bc after the ordinary one-pass relaxation."""
    import inspect
    from woof.core import lbc_nest_units, rk3_graph
    from woof.ingest import lateral_bc
    for module in (lbc_nest_units, rk3_graph):
        source = inspect.getsource(module)
        assert "relax_theta_inflow_only" not in source and "keep_outflow_theta_unrelaxed" not in source
    assert "keep_outflow_theta_unrelaxed(state, cfg, tendency, before)" in inspect.getsource(
        lateral_bc.apply_state_lateral_boundaries)


def test_whole_domains_and_ungraphed_runs_only(monkeypatch):
    """Named breakage: a tile seam or a captured RK3 graph would run WRF's zone under the key's name."""
    from woof.ingest import lateral_bc
    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    on = SimpleNamespace(specified=True, nested=False, lbc_outflow="forcing", relax_theta_inflow_only=True)
    whole = SimpleNamespace(lateral_boundaries=SimpleNamespace(seam_sides=()))
    tile = SimpleNamespace(lateral_boundaries=SimpleNamespace(seam_sides=("east",)))
    assert lateral_bc._inflow_only_theta(whole, on) is True
    assert lateral_bc._inflow_only_theta(whole, SimpleNamespace(
        specified=True, nested=False, lbc_outflow="forcing", relax_theta_inflow_only=False)) is False
    assert lateral_bc._inflow_only_theta(whole, SimpleNamespace(
        specified=False, nested=True, relax_theta_inflow_only=True)) is False
    with pytest.raises(RuntimeError, match="whole domains"):
        lateral_bc._inflow_only_theta(tile, on)
    monkeypatch.setenv("WOOF_RK3_GRAPH", "1")
    with pytest.raises(RuntimeError, match="RK3 CUDA graph"):
        lateral_bc._inflow_only_theta(whole, on)


def test_lateral_bc_imports_no_executor_module():
    """Named breakage: lateral_bc ships in the standalone preparation wheel; an import of an executor
    module (rk3_graph pulls in the dycore) stops that wheel's staging on an unresolved internal import."""
    import inspect
    from woof.ingest import lateral_bc
    source = inspect.getsource(lateral_bc)
    for module in ("rk3_graph", "woof.core.dycore", "from woof.core import dycore"):
        assert f"import {module}" not in source and f"core import {module}" not in source


def test_the_flag_is_not_a_state_attribute():
    """Named breakage: an attribute set on DomainState that the restart manifest does not classify
    stops every run at its first checkpoint scan (woof/io/restart.py), the flag off included."""
    import inspect
    from woof.ingest import lateral_bc
    source = inspect.getsource(lateral_bc)
    assert "state._lbc_" not in source


def test_batched_members_refuse_it_by_name():
    """Named breakage: batched members relax through the sealed kernel (every cell), so the key would be
    a dead switch there; the batched tables refuse it and the packed reservation declines it."""
    import inspect
    from woof.ensemble import prepared_component_reservation
    from woof.ensemble.batch_boundaries import MemberBoundaryTables
    with pytest.raises(ValueError, match="relax_theta_inflow_only"):
        MemberBoundaryTables.from_prepared((), replace(_config(), lbc_outflow="forcing", relax_theta_inflow_only=True),
                                           array_module=None, available_bytes=0)
    assert "relax_theta_inflow_only" in inspect.getsource(prepared_component_reservation)

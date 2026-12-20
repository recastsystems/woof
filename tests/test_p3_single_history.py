"""Check the one-category history against WRF 4.6.1 Registry.EM_COMMON:1600-1602."""
import numpy as np
import pytest

from woof.config import RunConfig
from woof.core.state import DomainState
from woof.io.history_layout import live_state_history_fields, produced_history_shapes
from woof.io.wrf_output_schema import REGISTRY_VAR_META
from tilestream.output import diagnostic_members


def config(mp):
    return RunConfig(nx=8, ny=8, nz=10, dx=3000., dy=3000., ztop=10000.,
                     dt=10., run_seconds=20., moist=True, mp_physics=mp)


@pytest.mark.parametrize("name,slot,units", [
    ("V_ICE", "p3_vmi", "m s-1"),
    ("D_ICE", "p3_di", "m"),
    ("RHO_ICE", "p3_rhopo", "kg m-3"),
])
def test_first_p3_category_in_initial_and_updated_history(name, slot, units):
    cfg = config(50)
    state = DomainState(cfg, array_module=np)
    shape = (cfg.nz, cfg.ny, cfg.nx)
    fields = live_state_history_fields(state)
    assert name in fields
    assert name.lower() not in fields and name + "2" not in fields
    assert produced_history_shapes(cfg)[name] == shape
    assert REGISTRY_VAR_META[name][1] == units
    np.testing.assert_array_equal(fields[name].view(np.uint32), 0)
    producer = state.scratch(shape, slot)
    producer[3, 2, 1] = 7.25
    assert live_state_history_fields(state)[name] is producer
    assert diagnostic_members(state)["diag/" + name] is producer


@pytest.mark.parametrize("mp", [8, 51, 52, 53])
def test_no_duplicate_diagnostics_on_other_schemes(mp):
    cfg = config(mp)
    state = DomainState(cfg, array_module=np)
    for slot in ("p3_vmi", "p3_di", "p3_rhopo"):
        state.scratch((cfg.nz, cfg.ny, cfg.nx), slot)
    names = {"V_ICE", "D_ICE", "RHO_ICE"}
    assert names.isdisjoint(live_state_history_fields(state))
    assert names.isdisjoint(produced_history_shapes(cfg))
    assert {"diag/" + name for name in names}.isdisjoint(diagnostic_members(state))


@pytest.mark.parametrize("categories,width", [(1, 1), (2, 2)])
def test_p3_ice_diagnostics_exclude_specified_strip(categories, width):
    """WRF solve_em.F:3618-3639 excludes these points from microphysics."""
    from types import SimpleNamespace
    from woof.core.microphysics import _restore_spec_zone_ring, spec_zone_ring_slices

    shape = (10, 8, 9)
    slices = spec_zone_ring_slices(*shape[1:], width)
    # Non-contiguous views exercise the ordinary slice fallback on a CPU.
    slots = {f"p3_{key}{suffix}": np.full(shape, 2.75, "f4", order="F")
             for key in ("vmi", "di", "rhopo")
             for suffix in ("", "2")[:categories]}
    state = SimpleNamespace(existing_scratch=slots.get, h_diabatic=None)
    _restore_spec_zone_ring(state, slices, [], set())
    expected = np.zeros(shape, dtype="f4")
    expected[:, width:-width, width:-width] = 2.75
    for name, data in slots.items():
        np.testing.assert_array_equal(data.view("u4"), expected.view("u4"),
                                      err_msg=name)

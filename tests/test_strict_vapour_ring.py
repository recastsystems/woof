"""Strict numerics holds water vapour alone at a specified root's edges, as wrf.exe does by default.

No namelist this port reads sets ``have_bcs_moist`` or ``have_bcs_scalar``, so both are WRF's default .false.
(Registry.EM_COMMON:2997; tests/data/hrrr_wrf_v4_1_21.nl states neither).  wrf.exe then relaxes and specifies
water vapour alone (dyn_em/solve_em.F:2312-2331) and gives every other moist species and scalar flow_dep_bdy
on the outer row (solve_em.F:2498-2500; share/module_bc.F:2388), whatever hydrometeor arrays wrfbdy carries.
The fast numerics keep the analysed hydrometeors on the ring (woof.boundary_fields).

Breakage this prevents: a strict run from HRRR, whose edges carry qc, qr, qi, qs and qg, relaxed and specified
all five toward the frames, where wrf.exe on the same namelist and files lets them flow out and brings none in.
"""
import inspect
from types import SimpleNamespace

import pytest

SUPPLIED = ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni", "nwfa", "nifa")


@pytest.fixture
def mode(monkeypatch):
    from woof import numerics

    def set_mode(name):
        monkeypatch.setattr(numerics, "peek", lambda: name)
    return set_mode


def test_strict_holds_water_vapour_alone_on_a_specified_root(mode):
    from woof.boundary_fields import ring_scalar_names, vapour_only_ring
    root = SimpleNamespace(specified=True, nested=False)
    mode("strict")
    assert vapour_only_ring(root)
    assert ring_scalar_names(root, SUPPLIED) == ("qv", "nwfa", "nifa")
    mode("fast")
    assert not vapour_only_ring(root)
    assert ring_scalar_names(root, SUPPLIED) == SUPPLIED, "the fast numerics keep the analysed ring"


def test_a_nest_keeps_its_parents_fields_under_strict(mode):
    """wrf.exe forces a nest's every moist field from its parent (solve_em.F:2312 ``config_flags%nested``)."""
    from woof.boundary_fields import ring_scalar_names
    mode("strict")
    nest = SimpleNamespace(specified=False, nested=True)
    assert ring_scalar_names(nest, SUPPLIED) == SUPPLIED


def test_the_step_reads_the_ring_through_it():
    """The RK scalar stage (relaxed and specified tendencies, then flow_dep_bdy on the rest), the step's
    force-back of the specified rows and the run record all take their names from ``ring_scalar_names``."""
    from woof import prepared_single_domain_forecast
    from woof.core import moist
    from woof.ingest import lateral_bc
    stage = inspect.getsource(moist.advance_scalars_stage)
    assert "recomputed_lbc = frozenset(ring_scalar_names(cfg," in stage
    assert "_apply_specified_scalar_flow_boundaries(\n            state, cfg, ru, rv, {*held_lbc, *recomputed_lbc})" in stage
    final = inspect.getsource(lateral_bc.apply_state_boundary_values)
    assert "scalars = ring_scalar_names(cfg," in final
    assert "closure_active(cfg) and not vapour_only_ring(cfg)" in final
    assert "ring_scalar_names(cfg," in inspect.getsource(prepared_single_domain_forecast._ring_hydrometeor_record)


FIELDS = ("u", "v", "theta", "phi", "mu", "qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni")


def _lone_force_back(monkeypatch, cfg):
    """The names the lone member's step forces back (lateral_bc.apply_state_boundary_values)."""
    from woof.ingest import lateral_bc
    calls = []
    interval = SimpleNamespace(fields=dict.fromkeys(FIELDS, 0))
    monkeypatch.setattr(lateral_bc, "_active_device_interval", lambda *a: (interval, 0., None, None))
    monkeypatch.setattr(lateral_bc, "_launch_mu_boundary_values", lambda *a: None)
    monkeypatch.setattr(lateral_bc, "_launch_finalize_field", lambda s, name, *a: calls.append(name))
    monkeypatch.setattr(lateral_bc, "specified_relaxes_w", lambda c: False)
    state = SimpleNamespace(qv=object(), lateral_boundaries=object(),
                            _lateral_boundary_device=SimpleNamespace(clock=object()))
    lateral_bc.apply_state_boundary_values(state, cfg)
    return [name for name in calls if name not in ("u", "v", "theta", "phi")]


def test_a_packed_member_takes_the_edges_it_takes_alone_under_strict(mode, monkeypatch):
    """Breakage this prevents: under strict numerics packed ensemble members forced their hydrometeors back
    on the specified rows and relaxed them (batch_boundaries, batch_moist), where the same member run alone
    holds water vapour alone and lets the rest flow (wrf.exe, have_bcs_moist off)."""
    from woof.ensemble.batch_boundaries import force_back_scalars
    from woof.ensemble.batch_moist import supplied_ring
    root = SimpleNamespace(specified=True, nested=False, spec_zone=1, mp_physics=8)
    mode("strict")
    lone = _lone_force_back(monkeypatch, root)
    assert lone == ["qv"]
    assert force_back_scalars(root, FIELDS) == lone
    assert supplied_ring(root, FIELDS) == frozenset({"u", "v", "theta", "phi", "mu", "qv"})
    mode("fast")
    assert {"qc", "qr", "qi", "qs", "qg"} <= set(force_back_scalars(root, FIELDS)), "fast keeps the analysed ring"
    assert supplied_ring(root, FIELDS) == frozenset(FIELDS)

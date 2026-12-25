"""A met_em nest that starts later than d01: what it is born from, and its checkpoints.

``woof run --met-em`` births a ``fine_input_stream = 2`` nest from its live
parent (WRF's med_nest_initial) on the ground its preparation built.  The
birth runs here on NumPy states through the real operators.  The whole run,
streamed and stopped across the birth, is proven on a card with real met_em
files (the fold record).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import constants as c
from woof.core.dycore import initialize_coordinate_reference
from woof.ensemble.state_sha import serialized_state_attrs
from woof.ingest.prepared_store import _slab_base, _window_mapping
from woof.ingest.real import _make_real_base
from woof.metem_forecast import (_merge_birth_slabs, born_from_parent_state,
                                  write_nest_birth_receipts)
from tests.test_nest_spawn_init import P_TOP, _experiment, _live_parent


@pytest.fixture(scope="module")
def birth():
    exp = _experiment()
    rows, columns = np.mgrid[0:exp.root.run.ny, 0:exp.root.run.nx]
    parent, grids = _live_parent(exp, parent_terrain=200.0 + 4.0 * rows + 2.0 * columns)
    nest, grid = exp.domains[1], grids[1]
    y, x = np.mgrid[0:nest.run.ny, 0:nest.run.nx]
    terrain = 320.0 + 150.0 * np.sin(x / 5.0) * np.cos(y / 4.0)
    from woof.ingest.nest_init import _coord_from_parent
    coord = _coord_from_parent(parent.state, exp.root.run)
    base = _make_real_base(coord, terrain, P_TOP, nest.run.base_temp, nest.run.hypsometric_opt)
    f, e = grid.coriolis_m()
    sina, cosa = grid.rotation_m()
    static = {"MAPFAC_M": grid.mapfac_m(), "MAPFAC_U": grid.mapfac_u(), "MAPFAC_V": grid.mapfac_v(),
              "F": f, "E": e, "SINALPHA": sina, "COSALPHA": cosa}
    return SimpleNamespace(exp=exp, parent=parent, nest=nest, coord=coord, base=base, static=static)


def _born(case, window=None, base=None, static=None):
    return born_from_parent_state(
        case.nest, case.parent, coord=case.coord, base=case.base if base is None else base,
        static=case.static if static is None else static, window=window, array_module=np)


def test_the_nest_stands_on_its_prepared_ground(birth):
    from woof.core.state import DomainState
    from woof.state_serialization_contract import setup_core_fingerprint
    state, receipt = _born(birth)
    # What a resumed run rebuilds before it reads the checkpoint.
    prepared = DomainState(birth.nest.run, array_module=np)
    prepared.load_base(birth.coord, birth.base)
    prepared.set_map_coriolis(
        *(birth.static[name] for name in ("MAPFAC_M", "MAPFAC_U", "MAPFAC_V", "F", "E")),
        sina=birth.static["SINALPHA"], cosa=birth.static["COSALPHA"])
    assert setup_core_fingerprint(state) == setup_core_fingerprint(prepared)
    assert receipt["terrain_max_abs_shift_m"] > 100.0
    # The winds are the parent's; only theta and qv answer the new column mass.
    from woof.ingest.nest_init import parent_only_init
    plain = parent_only_init(birth.nest, birth.parent, array_module=np).state
    np.testing.assert_array_equal(state.u, plain.u)
    np.testing.assert_array_equal(state.mup, plain.mup)
    assert np.abs(state.qv - plain.qv).max() > 0
    np.testing.assert_array_equal(state.thp, state.thp0)


@pytest.mark.parametrize("rows", [7, 16])
def test_a_nest_born_in_slabs_is_the_nest_born_whole(birth, rows):
    whole, account = _born(birth)
    ny, nx = birth.nest.run.ny, birth.nest.run.nx
    parts = []
    for start in range(0, ny, rows):
        count = min(rows, ny - start)
        slab, part = _born(birth, window=(slice(start, start + count), slice(0, nx)),
                           base=_slab_base(birth.base, start, count, ny),
                           static=_window_mapping(birth.static, start, count, ny))
        parts.append(part)
        for name in (*serialized_state_attrs(), "ht", "mub2d", "pb", "phb", "thb", "alb", "msft"):
            full, piece = getattr(whole, name, None), getattr(slab, name, None)
            if full is None or not hasattr(full, "shape") or full.ndim < 2:
                continue
            taken = count + (full.shape[-2] == ny + 1)
            np.testing.assert_array_equal(piece, full[..., start:start + taken, :], err_msg=name)
    merged = _merge_birth_slabs(parts)
    assert merged["terrain_max_abs_shift_m"] == account["terrain_max_abs_shift_m"]
    assert merged["positive_definite_clamp"] == account["positive_definite_clamp"]


def test_slab_accounts_add_up():
    entry = dict(cells=2, tolerance=1e-6, reference_peak=1.0, peak=0.5, most_negative=-1e-7)
    row = dict(ground="g", terrain_max_abs_shift_m=1.0, mub_max_abs_shift_pa=2.0,
               positive_definite_clamp={"nr": entry})
    other = dict(row, terrain_max_abs_shift_m=3.0,
                 positive_definite_clamp={"nr": dict(entry, cells=5, peak=0.7, most_negative=-2e-7)})
    merged = _merge_birth_slabs([row, other])
    assert merged["terrain_max_abs_shift_m"] == 3.0
    assert merged["positive_definite_clamp"]["nr"] == dict(
        entry, cells=7, peak=0.7, most_negative=-2e-7)


def test_birth_receipts_are_written_only_when_a_nest_was_born(tmp_path):
    write_nest_birth_receipts(tmp_path, SimpleNamespace(birth_receipts=[]))
    assert not (tmp_path / "nest-births.json").exists()
    write_nest_birth_receipts(tmp_path, SimpleNamespace(birth_receipts=[{"grid_id": 2}]))
    data = json.loads((tmp_path / "nest-births.json").read_text(encoding="utf-8"))
    assert data["births"] == [{"grid_id": 2}]


# ---- diff_opt = 1: WRF's t_init of a nest that has not stepped ----------------

class _HostState:
    def __init__(self, elapsed):
        self._scratch = {}
        self.elapsed_seconds = elapsed
        self.thp = np.full((3, 2, 2), 1.5, dtype=np.float32)
        self.thb = np.array([300.0, 301.0, 302.0], dtype=np.float32)

    def scratch(self, shape, slot, dtype=None):
        return self._scratch.setdefault(slot, np.zeros(shape, dtype=np.float32))


CFG = SimpleNamespace(diff_opt=1, polar=False)


def test_an_evolved_state_without_its_reference_is_still_refused():
    with pytest.raises(RuntimeError, match="diff1_theta_initial"):
        initialize_coordinate_reference(_HostState(elapsed=2700.0), CFG)


def test_a_nest_not_started_takes_its_reference_from_its_own_base():
    state = _HostState(elapsed=2700.0)
    initialize_coordinate_reference(state, CFG, evolved=False)
    np.testing.assert_array_equal(state._scratch["diff1_theta_initial"],
                                  np.broadcast_to(state.thb.reshape((-1, 1, 1)) - c.T0, state.thp.shape))


def test_an_existing_reference_is_never_replaced():
    state = _HostState(elapsed=0.0)
    state.scratch(state.thp.shape, "diff1_theta_initial")[...] = 7.0
    initialize_coordinate_reference(state, CFG, evolved=False)
    assert float(state._scratch["diff1_theta_initial"].max()) == 7.0


def test_a_nest_born_mid_run_takes_its_reference_at_birth():
    from woof.prepared_domain_tree_forecast import _capture_birth_coordinate_reference
    born = _HostState(elapsed=3600.0)
    _capture_birth_coordinate_reference(born, CFG)
    np.testing.assert_array_equal(born._scratch["diff1_theta_initial"],
                                  np.broadcast_to(born.thb.reshape((-1, 1, 1)) - c.T0, born.thp.shape))
    other = _HostState(elapsed=3600.0)
    _capture_birth_coordinate_reference(other, replace_cfg(diff_opt=2))
    assert other._scratch == {}


def replace_cfg(**changes):
    return SimpleNamespace(**{**vars(CFG), **changes})

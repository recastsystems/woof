"""Regressions exposed by the MP52 real restart and nested checkpoint runs."""
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import checkpoint, output, physics_inventory


def test_two_category_output_scatters_canonical_ice_diagnostics():
    slots = {name: np.full((2, 3, 4), i + 1, np.float32)
             for i, name in enumerate(("p3_vmi", "p3_di", "p3_rhopo",
                                       "p3_vmi2", "p3_di2", "p3_rhopo2"))}
    state = SimpleNamespace(qi2=np.ones((2, 3, 4), np.float32),
                            existing_scratch=slots.get, physics=None)
    members = output.diagnostic_members(state)
    names = ("v_ice", "d_ice", "rho_ice", "v_ice2", "d_ice2", "rho_ice2")
    assert set(members) == {"diag/" + name for name in names}
    for name, slot in zip(names, slots):
        assert members["diag/" + name] is slots[slot]
    state.qi2 = None
    assert output.diagnostic_members(state) == {}


def test_solar_split_provenance_survives_the_streamed_checkpoint_boundary():
    # radiation_callable: every PhysicsDriver carries one (None with no
    # radiation); the carrier scalars read its adapters' own scalars since
    # b1f12d2b92.
    driver = SimpleNamespace(call_counts={"radiation": 1},
                             ysu_nan_guard_fires=0, microphysics_updates=2,
                             _swdd_from_scheme=True, radiation_callable=None)
    state = SimpleNamespace(elapsed_seconds=12.0, physics=driver)
    values = physics_inventory.carrier_scalars(state)
    assert values["swdd_from_scheme"] is True
    header = {"elapsed_seconds": 12.0,
              "driver": {"call_counts": values["call_counts"],
                         "ysu_nan_guard_fires": 0,
                         "microphysics_updates": 2,
                         "swdd_from_scheme": True}}
    restored = checkpoint.restart_scalars(header)
    driver._swdd_from_scheme = False
    physics_inventory.set_carrier_scalars(state, restored)
    assert driver._swdd_from_scheme is True


def test_a_tile_starts_from_the_domains_scheme_counter():
    """The count a buffer's previous tile left never reaches the next tile.

    P3 (and the spectral bin scheme) act on the first step alone and keep
    their step count on the state.  Before this, tile 2 of a run's first
    step read the count tile 1 left and was taken for step two.
    """
    for name in physics_inventory.SCHEME_STEP_COUNTERS:
        before = physics_inventory.carrier_scalars(SimpleNamespace(elapsed_seconds=0.0))
        tile = SimpleNamespace(elapsed_seconds=15.0, **{name: 1})
        physics_inventory.set_carrier_scalars(tile, before)
        assert getattr(tile, name) is None      # the scheme counts from the clock
        setattr(tile, name, 1)                  # this tile's first call
        after = physics_inventory.carrier_scalars(tile)
        assert after[name] == 1
        for left_behind in (7, None):
            setattr(tile, name, left_behind)
            physics_inventory.set_carrier_scalars(tile, after)
            assert getattr(tile, name) == 1


def test_the_scheme_counters_are_the_ones_the_adapters_keep():
    """A renamed or new per-state step count has to join the carried set."""
    import re
    from pathlib import Path

    import woof

    core = Path(woof.__file__).parent / "core"
    kept = {name for path in core.glob("*.py")
            for name in re.findall(r"\bstate\.(\w*itimestep)\s*=(?!=)",
                                   path.read_text(encoding="utf-8"))}
    # _nwp_itimestep is the output window's count and has its own carrier row.
    assert kept - {"_nwp_itimestep"} == set(physics_inventory.SCHEME_STEP_COUNTERS)


def test_tiles_that_disagree_on_a_scheme_counter_stop_the_run():
    from tilestream.driver import TiledRunError, _advance_clock

    tiles = [SimpleNamespace(elapsed_seconds=15.0, p3_itimestep=n) for n in (1, 2)]
    with pytest.raises(TiledRunError, match="p3_itimestep"):
        _advance_clock({"elapsed_seconds": 0.0}, tiles, 0, physics_inventory)


def test_hail_aware_thompson_size_rows_ride_the_tile_transport():
    """mp 38's GRAUPEL_MVD, GRAUPEL_MVD_MAX and GRAUPEL_DENSITY are output-only
    scratch rows like P3's; without them in the transport every [tiles] run of
    mp 38 refused at its start.  The card half is
    tests/test_tiled_hail_size_gpu.py."""
    from woof.io.history_layout import THOMPSON_HAIL_SIZE_DIAGNOSTICS

    # tests/test_tiled_hail_size_gpu.py writes the same rows out as ROWS.
    assert THOMPSON_HAIL_SIZE_DIAGNOSTICS == (
        ("GRAUPEL_MVD", "mp_thompson_graupel_mvd"),
        ("GRAUPEL_MVD_MAX", "mp_thompson_graupel_mvd_max"),
        ("GRAUPEL_DENSITY", "mp_thompson_graupel_density"))
    slots = {slot: np.full((3, 4) if name.endswith("_MAX") else (2, 3, 4),
                           i + 1, np.float32)
             for i, (name, slot) in enumerate(THOMPSON_HAIL_SIZE_DIAGNOSTICS)}
    state = SimpleNamespace(existing_scratch=slots.get, physics=None)
    members = output.diagnostic_members(state)
    assert set(members) == {"diag/" + name for name, _ in THOMPSON_HAIL_SIZE_DIAGNOSTICS}
    for name, slot in THOMPSON_HAIL_SIZE_DIAGNOSTICS:
        assert members["diag/" + name] is slots[slot]
        assert output._DIAGNOSTIC_PRODUCERS[name] == ("scratch", slot)
    # A state with no stash (any other scheme) carries none of them.
    assert output.diagnostic_members(
        SimpleNamespace(existing_scratch={}.get, physics=None)) == {}

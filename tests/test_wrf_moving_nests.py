"""A WRF hurricane namelist's moving nests become WOOF-ArWen's own.

Named breakage: every namelist with a specified move or a vortex-following
key was refused with a paragraph about interpolation tables.
"""
import tomllib
from copy import deepcopy

import pytest

from woof.experiment import build_experiment
from woof.namelist_contract import _base_pair
from woof.namelist_import import import_parsed_namelists


def nested(domains, **moving):
    """The contract's one-domain pair with ``domains - 1`` nests in a chain."""
    wps, inp = _base_pair()
    geo, dm = wps["geogrid"], inp["domains"]
    wps["share"]["max_dom"] = dm["max_dom"] = [domains]
    size = [181, 91, 91][:domains]
    chain = dict(parent_id=[1, 1, 2], parent_grid_ratio=[1, 3, 3],
                 i_parent_start=[1, 60, 30], j_parent_start=[1, 60, 30],
                 e_we=size, e_sn=size)
    for key, column in chain.items():
        geo[key] = column[:domains]
        dm[key] = ([0] + column[1:domains]) if key == "parent_id" else column[:domains]
    dm.update(grid_id=[1, 2, 3][:domains], parent_time_step_ratio=[1, 3, 3][:domains],
              time_step=[60], dx=[12000.0], dy=[12000.0])
    geo.update(dx=[12000.0], dy=[12000.0])
    dm["e_vert"] = [dm["e_vert"][0]] * domains
    for section in inp.values():
        for key, column in section.items():
            if section is not dm and len(column) == 1 and key in (
                    "mp_physics", "ra_lw_physics", "ra_sw_physics", "radt",
                    "sf_sfclay_physics", "sf_surface_physics", "bl_pbl_physics",
                    "cu_physics", "history_interval"):
                section[key] = column * domains
    inp["bdy_control"].update(specified=[True] + [False] * (domains - 1),
                              nested=[False] + [True] * (domains - 1))
    dm.update({key: value if isinstance(value, list) else [value]
               for key, value in moving.items()})
    return wps, inp


def imported(domains, **moving):
    wps, inp = nested(domains, **moving)
    text, report = import_parsed_namelists(
        wps, inp, wps_path="namelist.wps", input_path="namelist.input")
    return build_experiment(tomllib.loads(text), source="moving").relocation, report


def test_a_list_of_moves_becomes_the_same_list():
    relocation, report = imported(
        2, num_moves=4, move_id=[2, 2, 2, 2], move_interval=[10, 30, 30, 99999],
        move_cd_x=[1, 1, 1, 1], move_cd_y=[0, -1, 0, 0])
    assert relocation.enabled and relocation.grid_id == 2 and relocation.follow is None
    assert [(m.at_seconds, m.di_parent_cells, m.dj_parent_cells)
            for m in relocation.moves] == [(600.0, 1, 0), (1800.0, 2, -1)]
    assert "1 of the 4 moves fall after the end" in report.warnings[0]
    assert "[[relocation.move]]" in {r.key: r.fixed_value for r in report.fixed}["num_moves"]


def test_vortex_following_becomes_the_pressure_tracker():
    relocation, report = imported(
        2, vortex_interval=[15, 15], max_vortex_speed=[40, 40],
        corral_dist=[8, 8], track_level=70000)
    follow = relocation.follow
    assert (relocation.grid_id, relocation.cadence_seconds,
            relocation.reach_speed_m_s) == (2, 900.0, 40.0)
    assert (follow.field, follow.level_hpa, follow.radius_km) == ("pressure", (700.0,), 100.0)
    # 40 m/s for 15 minutes is three 12 km cells.
    assert (follow.min_shift_cells, follow.max_shift_cells) == (1, 3)
    became = {r.key: str(r.fixed_value) for r in report.fixed}
    assert {"vortex_interval", "max_vortex_speed", "track_level"} <= set(became)
    assert "corral_dist" in {r.key for r in report.dropped}


def test_a_zero_time_to_move_is_followed_not_called_unused():
    relocation, report = imported(
        2, vortex_interval=[15, 15], max_vortex_speed=[40, 40],
        track_level=70000, time_to_move=[0.0, 0.0])
    assert relocation.enabled and relocation.follow is not None
    assert "time_to_move" not in {r.key for r in report.dropped}
    assert "from the start" in {r.key: str(r.fixed_value) for r in report.fixed}["time_to_move"]


def test_the_middle_grid_slides_for_the_inner_one():
    relocation, _ = imported(3, vortex_interval=[15, 15, 15], corral_dist=[8, 8, 8])
    assert relocation.grid_id == 3
    # d03 covers 30 of d02's 90 cells: 30 to spare each side, 8 of them kept.
    assert (relocation.containment.grid_id, relocation.containment.deadband_cells) == (2, 22)


@pytest.mark.parametrize("domains,moving", [
    (2, dict(num_moves=0)), (2, dict(num_moves=2)), (2, dict(corral_dist=[8, 8])),
    (1, dict(vortex_interval=15))])
def test_keys_that_move_nothing_are_noted(domains, moving):
    relocation, report = imported(domains, **moving)
    assert not relocation.enabled
    assert set(moving) <= {r.key for r in report.dropped}


def test_a_list_that_moves_two_nests_is_refused_by_name():
    wps, inp = nested(3, num_moves=2, move_id=[2, 3], move_interval=[10, 20],
                      move_cd_x=[1, 1], move_cd_y=[0, 0])
    with pytest.raises(ValueError, match="move_id.*moves d02, d03"):
        import_parsed_namelists(deepcopy(wps), inp, wps_path="namelist.wps",
                                input_path="namelist.input")

"""gfs_v17's card price carries the drag coordinate's step-1 copy on woof before 3.0.18.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.12): the drag coordinate now comes from the vertical grid
(woof.hex.gfs_v17_drag_coordinate), registered at the first step of every gfs_v17 forecast as a read-only broadcast
view (levels + 1, mesh). gpuwm 3.0.14 to 3.0.17 read it in the host's kdt-1 phase one through
gfs_v17_whole_mesh.interface_pressure, which copies it into a contiguous device array of one interface field in the
host's state width (binary32 in the gfs_v17 default, binary64 in the plain state) and holds it through that step's
physics. Every rank process copies the whole mesh. No run the price reads held that array, so on one card a 15 km
binary64 globe was asked 1,120 MiB under what its first step holds, and each rank of a split 15 km member 560 MiB
(binary32) or 1,120 MiB (binary64). gpuwm 3.0.18 reads the broadcast column without the copy, and its price does not
move.
"""
from __future__ import annotations

import pytest

from woof.hex import card_fit, device_admission as A, forecast_door as fd, gfs_v17_drag_coordinate as drag
from woof.hex import mesh_point, numerics

MIB = A.MIB
X15, X30, X60, X120 = 2_621_442, 655_362, 163_842, 40_962
LEG_A = 164_098                                  # a 60 km globe with a 1 x 1 degree 30 km box (completed on 32 GB)
IDLE_32GB_FREE_MIB = 31_642.6
B32, B64 = "gfs_v17:binary32", "gfs_v17"


@pytest.fixture
def engine(monkeypatch):
    """Report an installed woof version to the price, as importlib.metadata would."""
    def report(version):
        monkeypatch.setattr(drag, "installed_gpuwm", lambda: version)
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for name in ("GPUWM_FWD_SPEED", "WOOF_GFS_V17_FP32_POOL", "WOOF_HEX_GFS_V17_FAST_DEFAULT", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "_mode", "fast")
    return report


def field(cells, levels, width):
    return (levels + 1) * cells * width


def one_card(engine, version, cells, levels, key):
    engine(version)
    return A.arwen_suite_floor_bytes(cells, levels, key, numerics="fast")


def test_the_copy_is_one_interface_field_in_the_hosts_state_width():
    assert drag.step_one_copy_bytes(X15, 55, B32, gpuwm_version="3.0.17") == 56 * X15 * 4 == 587_203_008
    assert drag.step_one_copy_bytes(X15, 55, B64, gpuwm_version="3.0.17") == 56 * X15 * 8
    assert drag.step_one_copy_bytes(X60, 127, B64, gpuwm_version="3.0.14") == 128 * X60 * 8
    for version in ("3.0.18", "3.0.18.dev0", "3.1.0", "4.0.0"):
        assert drag.step_one_copy_bytes(X15, 55, B64, gpuwm_version=version) == 0, version
    # no woof here (a plan made before the install): priced as every woof this release ran on
    assert drag.step_one_copy_bytes(X60, 55, B32, gpuwm_version=None) == 56 * X60 * 4
    for suite in ("tempo_edmf", "rrfs_v2_tempo_candidate", "arwen_mpas_column", "hrrrv5", None):
        assert drag.step_one_copy_bytes(X15, 55, suite, gpuwm_version="3.0.17") == 0, suite


def test_the_version_is_the_engine_woof_carries():
    """(WOOF) its own number, 1.2.10, is not a gpuwm version: read as one, every gfs_v17 run was priced for the copy."""
    from woof.core.gfs_v17_whole_mesh import drag_sigma  # noqa: F401  (the 3.0.18 reader that makes no copy)
    from woof.hex import engine_pin

    drag._installed_gpuwm.cache_clear()
    assert drag.installed_gpuwm() == engine_pin.CARRIED_GPUWM and not drag.copies_at_step_one()


def test_a_15_km_ask_grows_by_the_field_on_3_0_17_and_not_on_3_0_18(engine):
    # binary64 (strict numerics, or the default held off): priced by its curve plus the margin, plus the whole field
    grown = one_card(engine, "3.0.17", X15, 55, B64) - one_card(engine, "3.0.18", X15, 55, B64)
    assert grown == pytest.approx(field(X15, 55, 8), abs=1)                       # 1,120.0 MiB
    # binary32, the default: past the completed 30 km shape, whose ask (87,997 MiB) leaves 0.3 MiB over its run's
    # 79,997 MiB peak plus the margin; that room takes 0.3 MiB of the field, the price the rest
    room = (87_997.0 - 79_997.0 * (1.0 + A.ROUTE_RUN_MARGIN)) * MIB
    grown = one_card(engine, "3.0.17", X15, 55, B32) - one_card(engine, "3.0.18", X15, 55, B32)
    assert grown == pytest.approx(field(X15, 55, 4) - room, abs=2)                 # 559.7 of 560.0 MiB
    for version in ("3.0.18", "3.0.19", "3.1.0"):
        assert one_card(engine, version, X15, 55, B32) == one_card(engine, "3.0.18", X15, 55, B32)


@pytest.mark.parametrize("key, width", [(B32, 4), (B64, 8)])
def test_each_rank_process_is_priced_the_whole_mesh_field(engine, key, width):
    # 15 km split over eight cards: each card's rank copies all 2,621,442 columns, not its own
    from woof.hex.mpasphys.rank_ledger import largest_rank

    local = largest_rank(X15, 8)["local_cells"]
    price = lambda version: (engine(version),                                       # noqa: E731
                             A.arwen_shared_card_floor_bytes([local], 55, key, mesh_cells=X15, numerics="fast"))[1]
    grown = price("3.0.17") - price("3.0.18")
    if key == B64:
        assert grown == pytest.approx(field(X15, 55, 8), abs=1)
    else:
        # between the completed 60 and 30 km shapes, straight from each one's ask with the field held: never under
        # the field less the room the 60 km run's ask leaves over its peak plus the margin
        room60 = (31_600.0 - 28_306.0 * (1.0 + A.ROUTE_RUN_MARGIN)) * MIB
        assert field(X15, 55, 4) - room60 - 2 <= grown <= field(X15, 55, 4) + 1
    # two rank processes of a 120 km member on one card: two fields
    two = lambda version: (engine(version),                                         # noqa: E731
                           A.arwen_shared_card_floor_bytes([20_481, 20_481], 55, key, mesh_cells=X120,
                                                           numerics="fast"))[1]
    assert two("3.0.17") - two("3.0.18") == pytest.approx(2 * field(X120, 55, width), abs=2)


def test_a_completed_shape_holds_the_copy_only_in_the_room_over_its_run_and_the_margin(engine):
    for version in ("3.0.17", "3.0.18"):
        # 60 km binary32: 31,600 MiB leaves 463.4 MiB over 28,306 MiB plus the margin, room for its 35.0 MiB; the ask is
        # that less what the compact physics scratch leaves free (woof.hex.physics_scratch)
        assert one_card(engine, version, X60, 55, B32) / MIB == pytest.approx(31_600.0 - 2_723.0, abs=0.1)
        # the completed 60 km + 30 km box shape still fits an idle 32 GB card
        assert one_card(engine, version, LEG_A, 55, B32) / MIB < IDLE_32GB_FREE_MIB
    # 120 km binary32: its ask is its run's peak plus the margin, so the whole 8.75 MiB is added
    assert one_card(engine, "3.0.17", X120, 55, B32) - one_card(engine, "3.0.18", X120, 55, B32) == pytest.approx(
        field(X120, 55, 4), abs=1)
    # 120 km at 127 levels, binary64: 31,600 MiB is under its 29,116 MiB run plus the margin; the field is added and
    # the shape still fits an idle 32 GB card; under the switch, the binary32 field (the plain state's cap)
    l127 = one_card(engine, "3.0.17", X120, 127, B64) / MIB
    assert l127 == pytest.approx(31_600.0 + field(X120, 127, 8) / MIB, abs=0.01) and l127 < IDLE_32GB_FREE_MIB
    assert one_card(engine, "3.0.17", X120, 127, B32) / MIB == pytest.approx(31_600.0 + field(X120, 127, 4) / MIB,
                                                                              abs=0.01)


def test_other_suites_do_not_move(engine):
    for suite in ("tempo_edmf", "rrfs_v2_tempo_candidate", "arwen_mpas_column", None):
        for cells in (X120, X60, 230_005, X30):
            prices = [one_card(engine, version, cells, 55, suite) for version in ("3.0.17", "3.0.18")]
            assert prices[0] == prices[1], (suite, cells, prices)
            ranks = [(engine(version), A.arwen_shared_card_floor_bytes([cells // 2, cells // 2], 55, suite,
                                                                       mesh_cells=cells, numerics="fast"))[1]
                     for version in ("3.0.17", "3.0.18")]
            assert ranks[0] == ranks[1], (suite, cells, ranks)


def _door(cells, free_mib, suite="gfs_v17"):
    return fd.admission_verdict(mesh="x1.2621442" if cells == X15 else "x1.163842", cells=cells,
                                free_bytes=int(free_mib * MIB), total_bytes=int((free_mib + 512) * MIB),
                                headroom_bytes=None, registry={}, model=None, suite=suite)


def test_the_forecast_door_asks_it_and_names_it(engine, monkeypatch):
    monkeypatch.setenv("WOOF_GFS_V17_FP32_POOL", "0")          # the binary64 state
    engine("3.0.18")
    before = _door(X15, 700_000.0)
    engine("3.0.17")
    after = _door(X15, 700_000.0)
    assert after.required_bytes - before.required_bytes == pytest.approx(field(X15, 55, 8), abs=1)
    runs = after.suite_runs
    assert runs["step_one_copy_bytes"] == field(X15, 55, 8) == runs["step_one_copy_added_bytes"]
    assert "woof 3.0.17 copies it into one interface field (56 x 2,621,442 columns in binary64)" in runs["step_one_copy"]
    assert "woof 3.0.18 reads it without the copy" in runs["step_one_copy"]
    assert "step-1 copy" in runs["basis"] and "step-1 copy" in runs["runs"]
    assert "step_one_copy" not in (before.suite_runs or {})
    # a refusal says why: 60 km binary64 on an idle 32 GB card
    refused = _door(X60, IDLE_32GB_FREE_MIB)
    with pytest.raises(Exception) as error:
        fd.require_admitted(refused)
    assert "drag coordinate's step-1 copy" in str(error.value)


def test_the_plan_asks_what_the_door_asks_and_prints_it(engine):
    card = mesh_point.resolve_card("b200")
    for version in ("3.0.17", "3.0.18"):
        engine(version)
        fit = card_fit.predict(X30, card=card, levels=55, dt_seconds=180, hours=24, suite="gfs_v17")
        door = A.arwen_suite_floor_bytes(X30, 55, B32, card=mesh_point.admission_profile(card["admission_card"]),
                                         numerics="fast") / MIB
        assert fit["required_free_mib"] == pytest.approx(door, abs=0.01), (version, fit["required_free_mib"], door)
        lines = card_fit.plan_memory_lines(fit)
        named = [line for line in lines if "step-1 copy" in line]
        assert (len(named) == 1 and "140.0 MiB" in named[0]) if version == "3.0.17" else not named, lines


def test_one_rank_holding_the_whole_mesh_is_priced_as_the_member_alone(engine):
    engine("3.0.17")
    for cells in (X120, X60, LEG_A, 164_118, 184_939, X30):
        for key in (B32, B64):
            alone = A.arwen_suite_floor_bytes(cells, 55, key, numerics="fast")
            for mesh in (None, cells):
                rank = A.arwen_shared_card_floor_bytes([cells], 55, key, mesh_cells=mesh, numerics="fast")
                assert rank == pytest.approx(alone, abs=1), (cells, key, mesh, rank, alone)

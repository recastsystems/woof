"""The plain 60 km globe asked 31,600 MiB free, all an idle 32 GB card has, so a card that also drives a display was
refused. 2,723 MiB of it was scratch for columns that wait for a thread (woof.hex.physics_scratch)."""
import pytest

from woof.hex import physics_scratch as ps
from woof.hex.physics_scratch import MIB

KEY = "gfs_v17:binary32"


@pytest.fixture(autouse=True)
def plain(monkeypatch):
    for name in (ps.ENV, "WOOF_HEX_COMPACT_SCRATCH", "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)


def test_the_block_is_the_engines_own_size():
    """What woof's own planners give at the two level counts the driver runs."""
    pbl = pytest.importorskip("woof.core.gfs_v17_pbl_conv_gwd_fast")
    for levels in (55, 60, 64):
        a_column = pbl.satmedmf_f32_fast_capacity(levels, 10) * 4
        assert ps.full_bytes(32, levels) == pytest.approx(32 * a_column, rel=0.02)
    assert ps.full_bytes(163_842, 55) / MIB == pytest.approx(3_747, abs=1)


def test_only_the_runs_that_hold_the_block_are_priced_with_the_small_one(monkeypatch):
    assert ps.saving_bytes(163_842, 55, KEY) / MIB == pytest.approx(2_723, abs=1)
    assert ps.saving_bytes(184_939, 55, KEY) == ps.saving_bytes(163_842, 55, KEY)   # no more than a measured run held
    assert ps.saving_bytes(40_962, 55, KEY) == 0                 # every column fits the small block
    assert ps.saving_bytes(163_842, 127, KEY) == ps.saving_bytes(655_362, 55, KEY) == 0   # the engine's own rule
    assert ps.saving_bytes(163_842, 55, "gfs_v17") == ps.saving_bytes(163_842, 55, "tempo_edmf") == 0
    monkeypatch.setenv(ps.ENV, "4096")                           # named by the user: the run is priced as it was
    assert ps.saving_bytes(163_842, 55, KEY) == 0


def test_a_card_with_room_keeps_the_large_block_and_a_short_one_says_what_it_does():
    need = 28_877 * MIB
    env = {}
    assert ps.settle(163_842, 55, KEY, required_bytes=need, free_bytes=31_642 * MIB, environ=env) is None and env == {}
    words = ps.settle(163_842, 55, KEY, required_bytes=need, free_bytes=29_500 * MIB, environ=env)
    assert env[ps.ENV] == "1024" and "1,024 MiB of scratch instead of 3,747 MiB" in words and "the same forecast" in words
    named = {ps.ENV: "2048"}
    assert ps.settle(163_842, 55, KEY, required_bytes=need, free_bytes=29_500 * MIB, environ=named) is None
    assert named == {ps.ENV: "2048"}


def test_the_forecast_door_admits_60_km_beside_a_display(monkeypatch):
    from woof.hex import device_admission as da, forecast_door as fd

    monkeypatch.setenv("WOOF_GFS_V17_FP32_POOL", "1")
    model = da.model_for_card(da.KNOWN_CARDS["32gib-170sm"], "global", levels=55)
    verdict = fd.admission_verdict(mesh="x1.163842", cells=163_842, free_bytes=29_500 * MIB, total_bytes=32_607 * MIB,
                                   headroom_bytes=None, registry={}, model=model, suite="gfs_v17", run_mode="fixed")
    assert verdict.admitted and "2,723 MiB of physics scratch" in verdict.suite_runs["basis"]
    # Priced again after the choice was made (a process the run starts): the same ask.
    monkeypatch.setenv(ps.ENV, "1024")
    monkeypatch.setenv("WOOF_HEX_COMPACT_SCRATCH", "1")
    assert da.arwen_suite_floor_bytes(163_842, 55, KEY) == da.arwen_shared_card_floor_bytes([163_842], 55, KEY)
    assert da.arwen_suite_floor_bytes(163_842, 55, KEY) / MIB == pytest.approx(28_877, abs=1)

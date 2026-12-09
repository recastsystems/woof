"""CPU tier: fast mode keeps a limited-area rank's idle pool blocks on a card it has to itself (woof.hex.device_memory_release).

Why (a speed-sprint record of 2 Dec 2026, conus3km, eight RTX PRO 6000 cards, default rules): at 15.4 % free the
run returned idle sets 57 times in its hour under the 15 % headroom rule, and one of its three radiation steps took
3.39 s against about 2.2 s for the others.  The tests pin the rule: kept down to the 10 % pressure floor in fast mode on a dedicated rank card; every
other run decides exactly as before.
"""

from __future__ import annotations

from types import SimpleNamespace

from woof.hex.device_memory_release import DevicePhaseRelease

GIB = 1 << 30
TOTAL = 97_887 * (1 << 20)


def _cp(free):
    runtime = SimpleNamespace(getDevice=lambda: 0, memGetInfo=lambda: (free, TOTAL))
    return SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))


def _release(env):
    return DevicePhaseRelease(cp=None, environ=env, clock=lambda: 0.0)


def test_default_rules_return_an_idle_set_at_fifteen_percent_free():
    rel = _release({"GPUWM_FWD_SPEED": "1"})
    assert rel._keep_idle(_cp(int(0.149 * TOTAL)), 20 * GIB) is False


def test_fast_dedicated_rank_card_keeps_it_down_to_the_floor():
    rel = _release({"GPUWM_FWD_SPEED": "1"})
    assert rel.keep_on_dedicated_rank_card() is True
    assert rel._keep_idle(_cp(int(0.149 * TOTAL)), 20 * GIB) is True
    rel2 = _release({"GPUWM_FWD_SPEED": "1"})
    rel2.keep_on_dedicated_rank_card()
    assert rel2._keep_idle(_cp(int(0.099 * TOTAL)), 20 * GIB) is False
    assert rel.receipt()["pool_release"]["dedicated_rank_card"] is True


def test_not_applied_without_fast_mode_or_with_a_knob_or_shared_card():
    for env in ({}, {"GPUWM_FWD_SPEED": "0"},
                {"GPUWM_FWD_SPEED": "1", "WOOF_HEX_POOL_RELEASE": "1"},
                {"GPUWM_FWD_SPEED": "1", "GPUWM_HEX_RELEASE_HEADROOM": "0.15"},
                {"GPUWM_FWD_SPEED": "1", "GPUWM_HEX_POOL_RELEASE_MIN_BYTES": "0"},
                {"GPUWM_FWD_SPEED": "1", "WOOF_HEX_MEMBER_MEMORY": "shared-card"},
                {"GPUWM_FWD_SPEED": "1", "WOOF_HEX_POOL_RELEASE": "0"}):
        rel = _release(env)
        assert rel.keep_on_dedicated_rank_card() is False, env
        assert "dedicated_rank_card" not in rel.receipt()["pool_release"]


def _cp_on(device, free):
    runtime = SimpleNamespace(getDevice=lambda: device, memGetInfo=lambda: (free, TOTAL))
    return SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))


def test_rule_is_held_per_card_for_rank_threads_in_one_process():
    """Breakage this prevents: rank threads share the process's one release object, so with devices 0,0,1 the lone
    rank on card 1 switched the rule on for the two ranks sharing card 0 as well, against the documented scope."""
    rel = _release({"GPUWM_FWD_SPEED": "1"})
    assert rel.keep_on_dedicated_rank_card(device=1) is True
    assert rel._keep_idle(_cp_on(1, int(0.149 * TOTAL)), 20 * GIB) is True
    assert rel._keep_idle(_cp_on(0, int(0.149 * TOTAL)), 20 * GIB) is False
    assert rel.receipt()["pool_release"]["dedicated_rank_card"] is True


def _hook(monkeypatch, env):
    import woof.hex.device_memory_release as dmr
    from woof.hex.mpasphys import samehost_v842

    import woof.hex.numerics as numerics

    monkeypatch.setattr(numerics, "_mode", "fast")   # fast mode runs in fast numerics; the battery sets strict
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    made = []

    def fake_process_release():
        rel = _release(env)
        made.append(rel)
        return rel

    monkeypatch.setattr(dmr, "process_release", fake_process_release)
    return samehost_v842.keep_pool_on_dedicated_rank_card, made


def test_rank_hook_marks_only_the_lone_ranks_card(monkeypatch):
    hook, made = _hook(monkeypatch, {"GPUWM_FWD_SPEED": "1"})
    assert hook([0, 0, 1], 0, 0) is False
    assert hook([0, 0, 1], 1, 0) is False
    assert made == []
    assert hook([0, 0, 1], 2, 1) is True
    assert made[-1].dedicated_rank_devices == {1}
    assert hook([0, 1], 1, 0) is True      # rank process: its card is ordinal 0 in the child
    assert made[-1].dedicated_rank_devices == {0}


def test_rank_hook_leaves_one_rank_runs_and_default_runs_alone(monkeypatch):
    hook, made = _hook(monkeypatch, {"GPUWM_FWD_SPEED": "1"})
    assert hook([0], 0, 0) is False
    assert hook(None, 0, 0) is False
    hook, made = _hook(monkeypatch, {})
    assert hook([0, 1], 0, 0) is False
    assert made == []                       # a default multi-card run never creates the release object here

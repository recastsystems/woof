"""The gfs_v17 door refuses the fast adjoint's reverse pass by name (WOOF_GFS_V17_ANALYTICAL_AD=1).

Breakage prevented: at 120 km the fast reverse pass failed the whole-state transpose check (relative gap 1.00), so a
user would get sensitivities that do not match the model. The tangent door stays open, and with the switch unset
nothing changes.
"""
import pytest

from woof.hex.ad import gfs_v17_door as D

ON = {"WOOF_GFS_V17_ANALYTICAL_AD": "1"}


def test_adjoint_test_runs_the_fast_reverse_it_checks():
    # 0.7.4: adjoint-test hands out no gradient; it is the door that measures the fix (it was refused)
    D.refuse_fast_reverse("adjoint-test", ON)


@pytest.mark.parametrize("door", ["sensitivity", "param-grad"])
def test_reverse_doors_are_refused_by_name_with_the_switch_on(door):
    with pytest.raises(D.GfsV17DoorError) as e:
        D.refuse_fast_reverse(door, ON)
    words = str(e.value)
    assert door in words and "WOOF_GFS_V17_ANALYTICAL_AD=1" in words
    assert "transpose" in words and "Unset" in words and "Nothing ran on a card" in words


def test_tangent_door_stays_open_with_the_switch_on():
    D.refuse_fast_reverse("tangent", ON)


@pytest.mark.parametrize("door", ["tangent", "adjoint-test", "sensitivity", "param-grad"])
@pytest.mark.parametrize("env", [{}, {"WOOF_GFS_V17_ANALYTICAL_AD": "0"}, {"WOOF_GFS_V17_ANALYTICAL_AD": "off"}])
def test_nothing_is_refused_with_the_switch_unset(door, env):
    D.refuse_fast_reverse(door, env)


def test_run_refuses_before_the_strict_restart(monkeypatch):
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    monkeypatch.setattr(D, "refuse_words", lambda args, door: None)

    def no_restart(door):
        raise AssertionError("the process restarted before the refusal")

    monkeypatch.setattr(D, "strict_process", no_restart)
    with pytest.raises(D.GfsV17DoorError):
        D.run("sensitivity", object())

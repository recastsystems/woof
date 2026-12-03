"""woof.ad.revolve: every schedule valid, optimal and using every slot that saves work.

Breakage this prevents: the archive's scheduler (fleet revolve.rs, checked in
the 2026-11-24 audit) reversed every step correctly but ran up to 6.4x the
minimum forward steps (N=120 with 2 slots: 7,140 against 1,120) and never used
its last slot, while its comments called it optimal.  Here the minimum comes
from a brute-force dynamic program, independent of the closed form the
scheduler uses.
"""
import numpy as np
import pytest

from woof.ad import revolve

N_MAX = 200
S_MAX = 16


def brute_force_table(n_max=N_MAX, s_max=S_MAX):
    """P[l][s]: fewest forward steps to reverse l steps holding s states (the start's included).

    Reverse l steps from a stored start with s slots: either (s == 1) recompute
    from the start for every step, or advance j steps, store that state, reverse
    the right part with s - 1 slots, then the left part with s slots.
    """
    INF = float("inf")
    P = np.full((n_max + 1, s_max + 1), INF)
    P[0, 1:] = 0
    P[1, 1:] = 0
    for l in range(2, n_max + 1):
        P[l, 1] = P[l - 1, 1] + (l - 1)
        for s in range(2, s_max + 1):
            j = np.arange(1, l)
            P[l, s] = np.min(j + P[l - j, s - 1] + P[j, s])
    return P


@pytest.fixture(scope="module")
def table():
    return brute_force_table()


def simulate(actions, steps, slots):
    """Execute a schedule on step counters; return (forward steps, slots used) or raise."""
    assert actions and actions[0].kind == "store" and actions[0].step == 0, "the start is stored first"
    stored = {}
    current = 0                 # the start state is current
    reversed_order = []
    forward = 0
    for a in actions:
        if a.kind == "store":
            assert current == a.step, f"store at {a.step} but the state is at {current}"
            assert 0 <= a.slot < slots, f"slot {a.slot} outside 0..{slots - 1}"
            stored[a.slot] = a.step
        elif a.kind == "restore":
            assert stored.get(a.slot) == a.step, f"slot {a.slot} holds {stored.get(a.slot)}, not {a.step}"
            current = a.step
        elif a.kind == "advance":
            assert current == a.step and a.end > a.step
            forward += a.end - a.step
            current = a.end
        elif a.kind == "reverse":
            assert current == a.step, f"reverse {a.step} with the state at {current}"
            reversed_order.append(a.step)
            current = None
    assert reversed_order == list(range(steps - 1, -1, -1)), reversed_order[:10]
    return forward, len(stored)


def test_closed_form_matches_brute_force(table):
    for l in range(1, N_MAX + 1):
        for s in range(1, S_MAX + 1):
            assert revolve.optimal_advances(l, s) == table[l, s], (l, s)


def test_known_values():
    # One slot: quadratic; enough slots: one forward pass.
    assert revolve.optimal_advances(120, 1) == 120 * 119 // 2
    assert revolve.optimal_advances(120, 120) == 119
    # The audit's three examples (its "snaps" count includes the start).
    assert revolve.optimal_advances(30, 6) + 30 == pytest.approx(2.80 * 30, abs=0.5)


def test_every_schedule_valid_optimal_and_using_its_slots(table):
    checked = 0
    for steps in range(1, N_MAX + 1):
        for slots in range(1, S_MAX + 1):
            acts = revolve.schedule(steps, slots)
            forward, used = simulate(acts, steps, slots)
            assert forward == table[steps, slots], (steps, slots, forward, table[steps, slots])
            assert forward == revolve.count_advances(acts)
            # A slot that would save forward steps is used.
            if slots > 1 and table[steps, slots] < table[steps, slots - 1]:
                assert used == slots, (steps, slots, used)
            checked += 1
    assert checked == N_MAX * S_MAX


def test_run_schedule_gives_the_stored_everything_gradient_bit_for_bit():
    """A toy model: x <- 1.1 sin(x) + 0.3 x, J = sum(w x_N); the adjoint through any schedule is equal."""
    rng = np.random.default_rng(3)
    x0 = rng.uniform(-1, 1, 64)
    w = rng.uniform(-1, 1, 64)
    steps = 23

    def step(x):
        return 1.1 * np.sin(x) + 0.3 * x

    def grad(slots):
        saved, cur, g = {}, {"x": x0.copy()}, {"g": w.copy()}
        revolve.run_schedule(
            revolve.schedule(steps, slots),
            save=lambda slot, k: saved.__setitem__(slot, cur["x"].copy()),
            load=lambda slot, k: cur.__setitem__("x", saved[slot].copy()),
            advance=lambda k: cur.__setitem__("x", step(cur["x"])),
            reverse=lambda k: g.__setitem__("g", g["g"] * (1.1 * np.cos(cur["x"]) + 0.3)))
        return g["g"]

    full = grad(steps)
    for slots in (1, 2, 3, 5, 8):
        assert grad(slots).tobytes() == full.tobytes(), slots


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        revolve.schedule(5, 0)
    with pytest.raises(ValueError):
        revolve.optimal_advances(5, 0)
    assert revolve.schedule(0, 3) == []

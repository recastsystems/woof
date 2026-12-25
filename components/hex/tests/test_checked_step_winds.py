"""A forecast that goes unstable names the hour, the place and the winds of the step that did, not of a later one.

THE BREAKAGE THIS PREVENTS (0.7.15): a step's check is read while the next step runs. The message named the checked
step's hour with the place and winds of the state after it, and on the suites' fast route, which tests the state at
output steps only, the hour itself was the next output's. No card: the arrays are numpy's."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import forecast_stop
from woof.hex.cuda_solve_region_v841 import FieldEnvelope
from woof.hex.mpasphys import deferred_checks_v842 as deferred
from test_forecast_stop import atmosphere


def words(field, solve):
    """What the two envelope kernels leave for one field."""
    view = np.asarray(field, "f4")[..., :solve]
    good, flat = np.isfinite(view), np.where(np.isnan(view), 0, view).ravel()
    bits = lambda value: int(np.float32(value).view(np.int32))      # noqa: E731
    holes = np.flatnonzero(~good)
    return [bits(np.nanmin(view)), bits(np.nanmax(view)), int(np.isnan(view).any()), int(np.abs(flat).argmax()),
            int(holes[0]) + 1 if len(holes) else 0, len(holes)]


def winds(state, cells=6, edges=9):
    return {"vertical_velocity": FieldEnvelope(words(state.saved.vertical_velocity, cells), cells),
            "normal_velocity": FieldEnvelope(words(state.saved.normal_velocity, edges), edges)}


@pytest.mark.parametrize("w_values,u_values", [
    ({(3, 2): -212.0}, {(1, 4): -187.0}), ({(2, 4): np.nan}, {}), ({(2, 4): np.nan, (4, 1): 140.0}, {(0, 0): np.nan}),
    ({(1, 1): 30.0, (3, 3): -30.0}, {(2, 2): 55.0})])
def test_the_checks_words_say_what_the_state_on_the_card_would(w_values, u_values):
    w, u = np.zeros((5, 6), "f4"), np.full((4, 9), 20.0, "f4")
    for at, value in w_values.items():
        w[at] = value
    for at, value in u_values.items():
        u[at] = value
    state = atmosphere(w, u)
    assert forecast_stop.of_checked_step(state, winds(state)) == forecast_stop.measure(state, np)
    w[:, 5] = 999.0          # a region's column past the ones it solves
    assert forecast_stop.of_checked_step(state, winds(state, cells=5))["cell"] != 5


def test_an_infinite_wind_is_written_as_a_number():
    w = np.zeros((5, 6), "f4")
    w[2, 3] = -np.inf
    found = forecast_stop.of_checked_step(atmosphere(w), winds(atmosphere(w)))
    assert found["cell"] == 3 and np.isfinite(found["vertical_wind_m_s"]) and found["values_not_a_number"] == 1
    assert "downdraft over 1,000 m/s" in forecast_stop.sentence(dict(found, forecast_hour=1.0, step=3, dt_seconds=20,
                                                                      next_dt_seconds=15))


def test_the_message_keeps_the_checked_steps_winds_when_the_state_has_moved_on(tmp_path):
    w = np.zeros((5, 6), "f4")
    w[3, 2] = 212.0
    checked = winds(atmosphere(w))
    w[3, 2], w[1, 4] = 0.0, -950.0                           # the step after it, in the same buffers
    said = forecast_stop.stop(tmp_path, FloatingPointError("step 3 vertical velocity 212 m/s"), step=3, dt=20.0,
                              model_seconds=60.0, atmosphere=atmosphere(w), cp=np, winds=checked)
    assert "34.00N 96.00W, 15.0 km" in str(said) and "updraft 212 m/s" in str(said)


class Card:
    """The few CuPy calls DeferredChecks makes, on numpy arrays."""
    int64 = np.int64
    stack = staticmethod(lambda values: np.stack(values).view(Words))
    concatenate = staticmethod(lambda values: np.concatenate(values).view(Words))

    class cuda:
        event = SimpleNamespace(done=True, synchronize=lambda: None)
        stream = SimpleNamespace(record=lambda: Card.cuda.event, wait_event=lambda event: None)
        get_current_stream = staticmethod(lambda: Card.cuda.stream)
        alloc_pinned_memory = staticmethod(bytearray)


class Words(np.ndarray):
    def get(self, out, stream, blocking):
        out[...] = self


def collector(state, monkeypatch):
    from woof.hex import cuda_solve_region_v841 as region

    class Kernels:
        decode_envelope = staticmethod(region.SolveRegionKernels.decode_envelope)

        def launch_envelope(self, fields):
            return np.array([words(array, solve) for _, array, solve in fields], np.int64).ravel().view(Words), [
                solve for _, _, solve in fields]

    monkeypatch.setattr(region.SolveRegionKernels, "for_cache", classmethod(lambda cls, cache: Kernels()))
    checks = deferred.DeferredChecks(Card)
    dycore = SimpleNamespace(cache=object(), atmosphere=state)
    deferred.watch_winds(checks, dycore, solve_cells=6, solve_edges=9)
    return checks, dycore


def test_a_refusal_carries_the_winds_of_its_own_step(monkeypatch):
    w = np.zeros((5, 6), "f4")
    checks, _ = collector(atmosphere(w), monkeypatch)
    w[3, 2] = 160.0
    checks.defer(np.array([1], np.int32), "the dycore refused", error=FloatingPointError)
    checks.flush(7)
    w[3, 2], w[0, 0] = 0.0, 990.0                            # step 8 has begun
    with pytest.raises(FloatingPointError, match="the dycore refused .*step 7") as refused:
        checks.flush(8)
    assert refused.value.deferred_check_step == 7
    assert refused.value.checked_winds["vertical_velocity"].strongest == 160.0


def test_the_run_stops_at_the_step_whose_wind_is_not_a_number(monkeypatch):
    w = np.zeros((5, 6), "f4")
    checks, _ = collector(atmosphere(w), monkeypatch)
    for step in (1, 2):
        checks.flush(step)
    w[2, 4] = np.nan
    checks.flush(3)
    w[:] = np.nan
    with pytest.raises(FloatingPointError, match="1 elements that are not a number .*step 3") as refused:
        checks.flush(4)
    found = forecast_stop.of_checked_step(atmosphere(w), refused.value.checked_winds)
    assert (found["cell"], found["level"], found["values_not_a_number"]) == (4, 2, 1)
    monkeypatch.setenv("WOOF_HEX_STEP_WINDS", "0")          # an adjoint recording's word
    assert collector(atmosphere(), monkeypatch)[0].winds is None


@pytest.mark.parametrize("late", [False, True])
def test_the_arwen_loop_hands_the_winds_of_the_refused_step(monkeypatch, tmp_path, late):
    """``late``: a health refusal read during the next step; else the endpoint's own validation flag."""
    import test_late_health_pipeline as pipeline
    from woof.hex.drivers import run_cuda_v841_forecast as forecast
    kept, given = {}, []
    real = forecast_stop.stop
    monkeypatch.setattr(forecast_stop, "stop", lambda out, error, **words: given.append(words) or real(out, error, **words))
    if not late:
        install = forecast.install_step_gate_batch

        def health(stack, step, cp, **words):
            return {"step": step}

        def drive_install(stack, cp):
            install(stack, cp)
            passes = stack["driver"].final_validation_reader

            def reader(atmosphere, flag):
                passes(atmosphere, flag)
                if atmosphere.state.time_seconds == 2 * forecast.DT_SECONDS:
                    stack["driver"]._refused_envelope = kept
                    raise FloatingPointError("v8.4.1 CUDA validation flag refused the outer step before publish: flag=1")
                return 0
            stack["driver"].final_validation_reader = reader

        real_setattr = monkeypatch.setattr

        def setattr_(target, name, value, *rest, **words):
            if target is forecast and name == "install_step_gate_batch":
                nonlocal install
                install, value = value, drive_install
            if target is forecast and name == "step_health_gate":
                value = health
            return real_setattr(target, name, value, *rest, **words)

        monkeypatch = SimpleNamespace(setattr=setattr_, setenv=monkeypatch.setenv, setitem=monkeypatch.setitem)
    with pytest.raises(forecast_stop.ForecastStopped, match="step 2"):
        pipeline._drive_forecast_loop(monkeypatch, tmp_path, 2, stop_on_refusal=False)
    assert given[0]["step"] == 2 and (given[0]["winds"] == {"step": 2} if late else given[0]["winds"] is kept)

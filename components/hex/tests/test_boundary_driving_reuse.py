"""The boundary tendency adjust and the end-of-step reset read the driving state through kept buffers."""
import pytest

from woof.hex import cuda_regional_forecast_v841 as m


class _Driving(m.PaddedRegionalDrivingState):
    """Records the ``out`` each read is given and hands back a new buffer only when none was given."""

    def __init__(self):
        self._support = {"cell": object(), "interface": object(), "edge": object()}
        self.calls = []

    def state_at(self, name, step_start, delta_t, out=None):
        self.calls.append(("state", name, out))
        return out if out is not None else object()

    def tendency(self, name, out=None):
        self.calls.append(("tendency", name, out))
        return out if out is not None else object()


def _runtime(driving):
    runtime = object.__new__(m.CudaRegionalRuntimeV841)
    runtime.driving = driving
    runtime.clock = 0.0
    runtime._speczone_buffers = {}
    runtime._speczone_support = None
    runtime._stage_offset = lambda rk_step: float(rk_step)
    return runtime


def _reads(runtime):
    return [runtime._speczone_values("ru", 1, key=("adjust", "ru")),
            runtime._driving_tendency("rho_zz"),
            runtime._driving_state_kept(("reset", "rho_zz"), "rho_zz", 20.0),
            runtime._speczone_values("ru", 1)]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("WOOF_HEX_BOUNDARY_DRIVING_REUSE", "WOOF_HEX_SPECZONE_REUSE", "WOOF_HEX_MEMBER_MEMORY"):
        monkeypatch.delenv(name, raising=False)


def test_each_read_keeps_its_own_buffer():
    driving = _Driving()
    runtime = _runtime(driving)
    first = _reads(runtime)
    assert len({id(x) for x in first}) == 4  # the adjust, tendency, reset and overwrite-pair buffers are separate
    driving.calls.clear()
    second = _reads(runtime)
    assert [id(x) for x in second] == [id(x) for x in first]
    assert all(out is not None for _, _, out in driving.calls)


def test_a_new_support_set_drops_the_kept_buffers():
    driving = _Driving()
    runtime = _runtime(driving)
    first = _reads(runtime)
    driving._support = dict(driving._support)
    driving.calls.clear()
    second = _reads(runtime)
    assert all(out is None for _, _, out in driving.calls)
    assert not {id(x) for x in first} & {id(x) for x in second}


@pytest.mark.parametrize("env", [{"WOOF_HEX_BOUNDARY_DRIVING_REUSE": "0"}, {"WOOF_HEX_MEMBER_MEMORY": "shared-card"}])
def test_switch_and_shared_card_fill_each_call(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    driving = _Driving()
    runtime = _runtime(driving)
    _reads(runtime)
    _reads(runtime)
    # adjust, tendency and reset reads get no kept buffer; the overwrite pair (WOOF_HEX_SPECZONE_REUSE) keeps its own
    assert [out for _, _, out in driving.calls[:3]] == [None, None, None]
    assert [out for _, _, out in driving.calls[4:7]] == [None, None, None]
    assert driving.calls[7][2] is not None


def test_speczone_switch_turns_every_kept_read_off(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_SPECZONE_REUSE", "0")
    driving = _Driving()
    runtime = _runtime(driving)
    _reads(runtime)
    _reads(runtime)
    assert all(out is None for _, _, out in driving.calls)

"""A JEDI background (``--jedi-background``) on the WOOF-ArWen route's same-host ranks is refused in one line before the
driver loads; a DA-cycling restart (``--da-analysis``) on those ranks is not.

THE BREAKAGE THIS PREVENTS: the background is the global cycling contract, and the ranks hold the physics fields and
edge winds only on their own columns; nothing assembles them. Until 0.7.6 the refusal came only from the rank driver,
after the door's whole preparation; a run the door gave several ranks by itself (a mesh one card does not hold, such
as the 15 km globe) learnt it only there. The analysis restart is cut to every rank by
samehost_restart_v841.scatter_analysis (tests/test_samehost_da_scatter.py) and reaches the driver.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from woof.hex import forecast_door as door
from woof.hex.drivers import samehost_forecast_v841 as samehost
from test_forecast_door import (_namespace, _registry, _proven_architecture,  # noqa: F401 (autouse fixtures)
                               _reference_card, _satisfied_seam_pin)
from test_large_global_admission import CARD, FREE, TOTAL


def test_the_line_names_the_flag_and_the_breakage():
    with pytest.raises(ValueError) as caught:
        samehost.refuse_rank_da_cycling(jedi_background=True)
    message = str(caught.value)
    assert "\n" not in message and "one rank" in message and "--jedi-background" in message
    assert "assemble" in message and "--da-analysis" not in message


def test_no_background_is_not_refused():
    samehost.refuse_rank_da_cycling(jedi_background=False)


def test_the_analysis_restart_is_no_longer_a_flag_of_the_refusal():
    import inspect
    assert "da_analysis" not in inspect.signature(samehost.refuse_rank_da_cycling).parameters


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("flag", ["jedi_background", "da_analysis"])
def test_the_door_refuses_the_background_and_passes_the_analysis(tmp_path, monkeypatch, named, flag):
    from woof.hex import init_physics, kernel_prewarm
    cp = SimpleNamespace(cuda=SimpleNamespace(
        Device=lambda device: nullcontext(),
        runtime=SimpleNamespace(getDeviceCount=lambda: 2, memGetInfo=lambda: (FREE, TOTAL),
            cudaDevAttrMaxThreadsPerMultiProcessor=39,
            deviceGetAttribute=lambda attribute, device: 1536,
            getDeviceProperties=lambda device: {"major": 12, "minor": 0,
                "name": b"measured 96 GB card", "multiProcessorCount": 188})))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr("woof.hex.samehost_admission.cuda_card_memory",
                        lambda cp, devices: {device: (FREE, TOTAL) for device in devices})
    for variable in ("GPUWM_NO_LOCAL_GPU", "WOOF_HEX_NO_LOCAL_GPU"):
        monkeypatch.delenv(variable, raising=False)
    restart = tmp_path / "restart.pkl"
    analysis = tmp_path / "analysis.nc"
    restart.write_bytes(b"checkpoint")
    analysis.write_bytes(b"analysis")
    cycling = {"da_analysis": analysis} if flag == "da_analysis" else {"jedi_background": True}
    args = _namespace(tmp_path, samehost_devices="0,1" if named else None, physics_suite="arwen_mpas_column",
                      restart_from=restart, **cycling)
    request = replace(door.resolve_request(args, registry=_registry()), cells=1_216_922)
    monkeypatch.setattr(door, "resolve_request", lambda arguments: request)
    monkeypatch.setattr(door, "load_registry", lambda repo: _registry())
    monkeypatch.setattr(door, "read_card_profile", lambda: CARD)
    monkeypatch.setattr(door, "measure_device_memory", lambda: (FREE, TOTAL))
    # Two ranks, named on the command line or chosen by the door for a mesh one card does not hold.
    options = {"devices": (0, 1), "layouts": [SimpleNamespace(n_local_cells=608_461)] * 2}
    monkeypatch.setattr(samehost, "request_options", lambda *a: options)
    monkeypatch.setattr(samehost, "automatic_options", lambda *a: options)
    monkeypatch.setattr(init_physics, "prepare_forecast_init", lambda init, *a: (init, None))
    monkeypatch.setattr(kernel_prewarm, "install_recorder", lambda: None)
    monkeypatch.setattr(kernel_prewarm, "start_replay", lambda **kw: None)
    loaded = []
    monkeypatch.setattr(door, "_load_drivers", lambda repo: loaded.append(True) or (_ for _ in ()).throw(
        AssertionError("the driver loaded")))
    if flag == "da_analysis":
        # Past the same-host line: the door goes on to load the driver.
        with pytest.raises(AssertionError, match="the driver loaded"):
            door.run_forecast(args)
        assert loaded == [True]
        return
    with pytest.raises(door.ForecastDoorRefusal) as caught:
        door.run_forecast(args)
    assert loaded == []
    message = str(caught.value)
    assert "--jedi-background" in message and "one rank" in message and "assemble" in message

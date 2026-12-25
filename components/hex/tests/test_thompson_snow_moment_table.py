"""Correct-mode WB12: Thompson reads a rain-snow table made with the snow moment it steps with.

THE BREAKAGE THIS PREVENTS: MPAS's qr_acr_qs (module_mp_thompson.F, as in WRF) works snow's second moment out from its mass
through a fit meant for another mass law; the column takes it straight, rs/am_s.  Between 0 and -2.5 C rain and snow
collected each other 14 per cent too fast and made 24 per cent too much graupel.  woof makes the table on the card and holds
it to its SHA-256; its own tests hold the values.
"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import thompson_aero_v842 as aero, thompson_v842 as core
from woof.hex.mpasphys.driver_v842 import resolve_namelist, table_declarations

NAMES = core.TABLE_ARGUMENTS[6:18]


@pytest.fixture
def card(monkeypatch):
    """A stand-in card, and woof's table maker handing out arrays that name their record."""
    stand_in = SimpleNamespace(asarray=np.asarray, float32=np.float32, float64=np.float64, cuda=SimpleNamespace(
        Device=lambda: SimpleNamespace(id=0), get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None)))
    asked = []

    def rain_snow(axis):
        asked.append(axis)
        return tuple(np.full(core.TABLE_SHAPES[NAMES[0]], float(q), order="F") for q in range(12))

    monkeypatch.setitem(sys.modules, "woof.table_kernels", SimpleNamespace(rain_snow=rain_snow))
    monkeypatch.setattr(core, "_RAIN_SNOW", {})
    return stand_in, asked


@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_the_step_reads_the_table_made_for_its_moment(card, kind):
    cp, asked = card
    tables = {n: np.full(core.TABLE_SHAPES[n], -1.0, kind, order="F") for n in core.TABLE_ARGUMENTS[:18]}
    for _ in range(2):
        laid = core.with_own_snow_moment(tables, cp)
        for q, name in enumerate(NAMES):
            assert laid[name].dtype == kind and laid[name].flags.f_contiguous and (laid[name] == q).all(), name
        assert all(laid[n] is tables[n] for n in core.TABLE_ARGUMENTS[:6])
    assert asked == [core.TABLE_SHAPES[NAMES[0]][0]] == [28]                # made once, on MPAS's own axis of 28 contents
    assert all((tables[n] == -1.0).all() for n in NAMES)            # an exact run of the same process keeps MPAS's


@pytest.mark.parametrize("scheme", ["mp_thompson", "mp_thompson_aerosols"])
def test_a_plain_run_carries_it_and_an_exact_run_does_not(scheme):
    deck = f"&physics\nconfig_physics_suite='convection_permitting'\nconfig_microp_scheme='{scheme}'\n/"
    assert "WB12" in resolve_namelist(deck, physics_mode="correct", default_backend="hex-cuda").corrections
    assert not resolve_namelist(deck, physics_mode="exact", default_backend="hex-cuda").corrections
    assert "WB12" in table_declarations("microphysics", scheme, "hex-cuda")


@pytest.mark.parametrize("module", [core, aero])
def test_the_compiled_text_does_not_know_it(module):
    """The kernel packs are keyed by the text and the corrections in it: WB12 must not ask for another one."""
    import inspect
    text = inspect.getsource(module.launch_driver)
    drop = text.index("OWN_SNOW_MOMENT)", text.index("with_own_snow_moment"))
    assert drop < text.index("tuple(corrections)")

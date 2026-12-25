"""TEMPO's test for a trace of graupel stays TEMPO's own unless a run names the coarser one (CPU tier).

THE BREAKAGE THIS PREVENTS (before 0.7.15): fast TEMPO dropped graupel below 1e-9 kg/kg by default, and rain then
evaporated at its full rate where TEMPO slows it beside melting graupel: 55 % too fast at the warm points of a real 3 km
hrrrv5 step that held rain and such a trace.
"""
import pytest

from woof.hex.mpasphys.rrfs import tempo_v303 as tempo
from woof.hex.mpasphys.rrfs import tempo_tinymass_v303 as tiny

MATHS = "// device maths\n"
GRAUPEL = "if (qg1d[k] + qgten[k] * C.global_dt > PS(r1)) {"


def test_strict_column_keeps_r1():
    assert tempo._column_source("strict") is tempo._COLUMN
    assert GRAUPEL in tempo.warp_source(MATHS, max_levels=59, numerics="strict")


def test_the_plain_fast_column_keeps_tempos_own_test(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_TEMPO_TINY_MASS", raising=False)
    from woof.hex.mpasphys.rrfs import tempo_fast_v325, tempo_phase_v303, tempo_phase_v325, tempo_v325
    columns = (tempo.warp_source(MATHS, max_levels=59, numerics="fast"), tempo_v325._column_source("fast"),
               tempo_fast_v325.fast_column(tempo_v325._COLUMN), tempo_phase_v303.fast_column(), tempo_phase_v325.fast_column())
    rounded = GRAUPEL.replace("qgten[k] * C.global_dt", "tempo_round_product(qgten[k], C.global_dt)")    # rounded_step_source
    assert rounded != GRAUPEL
    for column in columns:
        own = [text for text in (GRAUPEL, rounded) if text in column]
        assert len(own) == 1 and own[0].replace("PS(r1)", tiny.QMIN) not in column


@pytest.mark.parametrize("setting,count", [("off", 0), ("graupel", 1), ("precip", 3)])
def test_knob(monkeypatch, setting, count):
    monkeypatch.setenv("WOOF_HEX_TEMPO_TINY_MASS", setting)
    assert tempo._column_source("fast").count(f"> {tiny.QMIN}) {{") == count


def test_knob_refuses_unknown_values():
    with pytest.raises(ValueError):
        tiny.species("hail")

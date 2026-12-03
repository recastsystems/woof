# SPDX-License-Identifier: Apache-2.0
"""config_mynn_math: the MYNN-EDMF v6.1.1 fast arithmetic is opt-in and off by default (CPU)."""
import pytest

from woof.hex.mpasphys.rrfs import mynn_math


def test_off_unless_named():
    assert mynn_math.selection({}, environ={}) == "exact"
    assert mynn_math.selection({}, environ={"WOOF_HEX_MYNN_FAST_MATH": "0"}) == "exact"
    assert mynn_math.selection({}, environ={"WOOF_HEX_MYNN_FAST_MATH": "1"}) == "fast"
    assert mynn_math.selection({"config_mynn_math": "fast"}, environ={}) == "fast"
    assert mynn_math.selection({"config_mynn_math": "exact"}, environ={"WOOF_HEX_MYNN_FAST_MATH": "1"}) == "exact"
    with pytest.raises(mynn_math.MynnMathRefusal):
        mynn_math.selection({"config_mynn_math": "quick"}, environ={})


def test_strict_numerics_refuses_a_named_fast_and_ignores_the_word(monkeypatch):
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    with pytest.raises(mynn_math.MynnMathRefusal):
        mynn_math.configure(None, {"config_mynn_math": "fast"})
    monkeypatch.setenv("WOOF_HEX_MYNN_FAST_MATH", "1")
    mynn_math.configure(None, {})
    assert mynn_math.SELECTED == "exact" and not mynn_math.fast_selected()


def test_fast_numerics_installs_the_selection(monkeypatch):
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.delenv("WOOF_HEX_MYNN_FAST_MATH", raising=False)
    mynn_math.configure(None, {})
    assert not mynn_math.fast_selected()
    mynn_math.configure(None, {"config_mynn_math": "fast"})
    assert mynn_math.fast_selected()
    mynn_math.configure(None, {})
    assert not mynn_math.fast_selected()



def test_the_exact_source_carries_no_fast_text_and_the_fast_source_is_built_from_it():
    """THE BREAKAGE THIS PREVENTS: the drop wrote its fast branches into ARRAY_SUPPORT itself, so the exact module's
    source changed, missed every compiled artifact keyed by it, and a 3 km hrrrv5 run compiled MYNN for 62 s more at
    start and spent 10 ms more a step in outer physics (RTX 5090, 26 Nov). The exact text stays the candidate's."""
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as m
    assert "HEX_MYNN_FAST_MATH" not in m.ARRAY_SUPPORT
    fast = m.fast_array_support()
    assert "HEX_MYNN_FAST_MATH" in fast and "(double)((float)a + (float)b)" in fast
    assert "r6_nan(a,b,__dadd_rn(a,b))" not in fast and "r6_nan(a,b,__dadd_rn(a,b))" in m.ARRAY_SUPPORT

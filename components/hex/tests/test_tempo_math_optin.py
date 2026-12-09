# SPDX-License-Identifier: Apache-2.0
"""config_tempo_math: TEMPO's mixed-precision column is opt-in and off by default (CPU).

``mixed`` keeps hex's fast binary32 TEMPO column (hrrrv5's v3.0.3 copy, and v3.2.5) and computes its
sensitive routines in binary64 (woof.hex.mpasphys.rrfs.tempo_math); for ``tempo_edmf`` it selects the
engine's ``tempo_precision = "mixed"`` (gpuwm 3.0.8) through the developer word.  ``exact`` runs the
exact TEMPO column in fast numerics.  The default, ``default``, is unchanged."""
import pytest

from woof.hex.mpasphys.rrfs import tempo_math


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for word in (tempo_math.WORD, "WOOF_TEMPO_FAST_FLOAT"):
        monkeypatch.delenv(word, raising=False)
    monkeypatch.setattr(tempo_math, "SELECTED", "default")
    monkeypatch.setattr(tempo_math, "_EXPLICIT_DEFAULT", False)


def test_off_unless_named():
    assert tempo_math.selection({}, environ={}) == "default"
    assert tempo_math.selection({}, environ={tempo_math.WORD: "0"}) == "default"
    assert tempo_math.selection({}, environ={tempo_math.WORD: "1"}) == "mixed"
    assert tempo_math.selection({"config_tempo_math": "mixed"}, environ={}) == "mixed"
    assert tempo_math.selection({"config_tempo_math": "exact"}, environ={tempo_math.WORD: "1"}) == "exact"
    with pytest.raises(tempo_math.TempoMathRefusal):
        tempo_math.selection({"config_tempo_math": "half"}, environ={})


def test_strict_numerics_refuses_a_named_mixed_and_ignores_the_word(monkeypatch):
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    with pytest.raises(tempo_math.TempoMathRefusal, match="fast-numerics option"):
        tempo_math.configure(None, {"config_tempo_math": "mixed"})
    monkeypatch.setenv(tempo_math.WORD, "1")
    tempo_math.configure(None, {})
    assert tempo_math.SELECTED == "default" and not tempo_math.mixed_selected()


def test_fast_numerics_installs_the_selection_and_the_engine_word(monkeypatch):
    """Named, mixed selects hex's guardrailed column and sets the word the engine's tempo_edmf TEMPO reads."""
    import os
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    tempo_math.configure(None, {})
    assert not tempo_math.mixed_selected() and not tempo_math.exact_selected()
    tempo_math.configure(None, {"config_tempo_math": "mixed"})
    assert tempo_math.mixed_selected() and os.environ[tempo_math.WORD] == "1"
    tempo_math.configure(None, {"config_tempo_math": "exact"})
    assert tempo_math.exact_selected() and not tempo_math.mixed_selected()
    assert os.environ[tempo_math.WORD] == "0" and os.environ["WOOF_TEMPO_FAST_FLOAT"] == "0"
    tempo_math.configure(None, {"config_tempo_math": "default"})
    assert not tempo_math.mixed_selected()


@pytest.mark.parametrize("version", ["v3.2.5", "v3.0.3"])
def test_the_binary64_maths_go_in_before_the_generic_pow(version):
    """THE BREAKAGE THIS PREVENTS: with tempo_pow(double, double) declared after the fast column's generic
    tempo_pow template, a (double, float) call in a promoted routine (reflectivity_10cm's rain and graupel
    intercepts) recursed into the template without end and NVRTC deleted it: NaN refl10cm on 3 km hrrrv5."""
    mixed = tempo_math.apply_mixed_guardrails(_fast_columns()[version])
    generic = mixed.index(tempo_math._GENERIC_POW)
    for decl in ("TEMPO_HD double tempo_pow(double x, double y)", "TEMPO_HD double tempo_exp(double x)",
                 "TEMPO_HD double tempo_log10(double x)", "TEMPO_HD double tempo_pow_with_d("):
        assert 0 <= mixed.index(decl) < generic, decl
    assert mixed.count(tempo_math._GENERIC_POW) == 1


def _fast_columns():
    from woof.hex.mpasphys.rrfs import tempo_v303, tempo_v325, tempo_fast_v325
    from woof.hex.mpasphys.rrfs.tempo_allfloat_v303 import all_float_source
    from woof.hex.mpasphys.rrfs.tempo_fastdp_v303 import fast_dp_source
    from woof.hex.mpasphys.rrfs.tempo_fastsed_v303 import fast_sed_source
    from woof.hex.mpasphys.rrfs.tempo_tinymass_v303 import tiny_mass_source
    col325 = tempo_fast_v325.fast_column(tempo_v325.corrected_column(tempo_v325.CORRECTIONS))
    col303 = tiny_mass_source(all_float_source(fast_dp_source(fast_sed_source(
        tempo_v303.corrected_sources(tempo_v303.CORRECTIONS)[0]))))
    return {"v3.2.5": col325, "v3.0.3": col303}


@pytest.mark.parametrize("version", ["v3.2.5", "v3.0.3"])
def test_the_guardrails_promote_the_sensitive_routines(version):
    col = _fast_columns()[version]
    mixed = tempo_math.apply_mixed_guardrails(col)
    assert "using mp_acc = double;" in mixed and "TEMPO_HD double tempo_exp(double x)" in mixed
    assert "mp_acc calc_rslf(" in mixed and "mp_acc calc_rsif(" in mixed
    assert "mp_acc calc_rslf(" not in col
    # The corrected column's fixes (TP7, the closed collections) are in the text the guardrails transform.
    assert mixed.count("TP7") == col.count("TP7")


def test_a_drifted_column_is_refused_by_name():
    with pytest.raises(ValueError, match="tempo_gamma anchor"):
        tempo_math.apply_mixed_guardrails("TEMPO_HD float tempo_gamma(float x) { return tgammaf(x); }\n")
    with pytest.raises(ValueError, match="generic tempo_pow template"):
        tempo_math.apply_mixed_guardrails("TEMPO_HD float tempo_gamma(float x) {return tgammaf(x);}\n")


def test_the_default_and_exact_sources_carry_no_mixed_text(monkeypatch):
    from woof.hex import numerics
    from woof.hex.mpasphys.rrfs import tempo_v303
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    tempo_math.configure(None, {})
    assert "mp_acc" not in tempo_v303._column_source("fast", tempo_v303.CORRECTIONS)
    assert "mp_acc" not in tempo_v303._column_source("strict", tempo_v303.CORRECTIONS)

"""The names and flags of TEMPO's depletion limiters (CPU)."""
import pytest

from woof.core import tempo_runtime as trt


def test_the_closed_limiter_is_the_default_and_closed_reclosure_its_older_name(monkeypatch):
    """Until 3.0.20 "closed-reclosure" was a second pass over the limits, off by default.  The closed limiter now
    limits the giver before the taker, once; the older name is still accepted and runs the same text."""
    from woof import numerics
    assert "closed-reclosure" in trt.RAIN_SNOW_LIMITERS
    assert trt.closed_flag("closed-reclosure") == trt.closed_flag("closed") == 1
    assert trt.closed_flag("upstream") == trt.closed_flag("upstream", "gfs") == 0
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    assert trt.rain_snow_limiter("auto") == "closed"
    assert trt.rain_snow_limiter("closed-reclosure") == "closed-reclosure"
    with pytest.raises(ValueError):
        trt.rain_snow_limiter("reclosure")


def test_the_kernels_hold_one_pass_of_the_limits():
    for version in ("v3.0.3", "v3.2.5"):
        text = (trt.kernel_dir(version) / "tempo_column.cuh").read_text(encoding="utf-8")
        assert text.count("const bool graupel_first = closed && !(temp[k] < PS(t0));") == 1, version
        assert text.count("tempo_limit_graupel(P, C, k, closed, l_qg, rg, T);") == 2, version


def test_gfs_v17_books_no_trace_at_the_ground():
    """GFS v17's constants take flag 2: closed, but a level below low_limit_mass_for_precip gives the ground nothing,
    because GFS v17 reads the frozen share of the precipitation whatever its amount."""
    assert trt.closed_flag("closed", "gfs") == trt.closed_flag("closed-reclosure", "gfs") == 2
    text = (trt.kernel_dir("v3.2.5") / "tempo_column.cuh").read_text(encoding="utf-8")
    assert "if (C.rain_snow_closed_flag == 1 || xr[1] > PS(low_limit_mass_for_precip)) {" in text


def test_the_hex_column_suite_offers_the_same_values():
    from woof.core.mpas_column_suite import GENERATION_SELECTORS
    assert GENERATION_SELECTORS["tempo_rain_snow_limiter"]["values"] == ("auto", "closed", "closed-reclosure", "upstream")

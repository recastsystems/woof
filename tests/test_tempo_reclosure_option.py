"""The opt-in TEMPO re-closure pass is a third limiter value, not the default (CPU)."""
import pytest

from woof.core import tempo_runtime as trt


def test_closed_reclosure_is_named_and_auto_is_plain_closed(monkeypatch):
    from woof import numerics
    assert "closed-reclosure" in trt.RAIN_SNOW_LIMITERS
    assert trt._CLOSED_FLAG == {"upstream": 0, "closed": 1, "closed-reclosure": 2}
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    assert trt.rain_snow_limiter("auto") == "closed"
    assert trt.rain_snow_limiter("closed-reclosure") == "closed-reclosure"
    with pytest.raises(ValueError):
        trt.rain_snow_limiter("reclosure")


def test_the_kernels_run_the_reclosure_pass_only_at_flag_two():
    for version in ("v3.0.3", "v3.2.5"):
        text = (trt.kernel_dir(version) / "tempo_column.cuh").read_text(encoding="utf-8")
        assert text.count("if (C.rain_snow_closed_flag == 2) {") == 1, version
        assert "closed-reclosure, opt-in" in text, version


def test_the_hex_column_suite_offers_the_same_values():
    from woof.core.mpas_column_suite import GENERATION_SELECTORS
    assert GENERATION_SELECTORS["tempo_rain_snow_limiter"]["values"] == ("auto", "closed", "closed-reclosure", "upstream")

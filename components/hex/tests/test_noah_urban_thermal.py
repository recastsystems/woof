"""Experimental urban thermal mode of the hex Noah port (HEX-T2-NIGHT part urban, 2026-12-10).

Default and strict numerics keep MPAS-A 8.4.2's urban DF1 = 3.24 byte for byte; the opt-in
WOOF_HEX_NOAH_URBAN_THERMAL=soil drops the override in all four places; df1:<v> sets another value.
No device needed: these check the composed kernel source the card compiles.
"""
import pytest

from woof.hex import numerics
from woof.hex.mpasphys import noah_v842 as noah

LITERAL = "0x1.9eb8520000000p+1f"  # 3.24f


def _source():
    return (noah._device_math_source() + noah._CORE_CUDA + noah._ENTRY_CUDA + noah._LANDUSE_CUDA
            + noah._MPAS_IO_CUDA + noah._STATE_CUDA)


@pytest.fixture
def mode(monkeypatch):
    def set_(value, numerics_mode="fast"):
        if value is None:
            monkeypatch.delenv(noah.URBAN_THERMAL_ENV, raising=False)
        else:
            monkeypatch.setenv(noah.URBAN_THERMAL_ENV, value)
        monkeypatch.setattr(numerics, "_mode", numerics_mode)
    yield set_


def test_default_is_mpas_and_byte_identical(mode):
    mode(None)
    source = _source()
    assert noah.urban_thermal() == "mpas"
    assert noah._urban_thermal_source(source) is source
    assert source.count(LITERAL) == 4


def test_strict_numerics_byte_identical_and_refuses_the_experiment(mode):
    mode(None, "strict")
    source = _source()
    assert noah._urban_thermal_source(source) == source
    mode("soil", "strict")
    with pytest.raises(ValueError, match="strict"):
        noah._urban_thermal_source(source)


def test_soil_mode_drops_all_four_urban_overrides(mode):
    mode("soil")
    source = _source()
    with pytest.warns(UserWarning, match="EXPERIMENTAL"):
        changed = noah._urban_thermal_source(source)
    assert LITERAL not in changed
    assert changed.count("urban DF1 override off") == 2 and changed.count("urban DF1N override off") == 2
    # nothing else in the kernel moves: the urban heat capacity (HRT :1633) and every other line stay
    assert changed.count("CSOIL_LOC = 0x1.6e36000000000p+21f;") == 1
    assert len(changed.splitlines()) == len(source.splitlines())


def test_df1_value_mode(mode):
    mode("df1:1.0")
    with pytest.warns(UserWarning):
        changed = noah._urban_thermal_source(_source())
    assert LITERAL not in changed
    assert changed.count("{ DF1 = 0x1.0000000000000p+0f; }") == 2
    assert changed.count("{ DF1N = 0x1.0000000000000p+0f; }") == 2


@pytest.mark.parametrize("bad", ["on", "df1:", "df1:-1", "df1:nan", "3.24"])
def test_bad_values_refused(mode, bad):
    mode(bad)
    with pytest.raises(ValueError):
        noah.urban_thermal()

"""Thompson's ice where cloud freezes below -38 C: the default kernels against WRF's own words, on the processor.

THE BREAKAGE THIS PREVENTS (3.0.20).  The ice fallout of the default form of mp_physics=8 applied the 300 micron size
bound again without the cap of 999 crystals per litre that WRF applies after it.  Ice above 1.18 g m-3, which a strong
updraft makes where its cloud freezes, fell too slowly: 17 percent less of it reached the ground of these columns in one
18 s step.  The WRF 3.9 generation of mp_physics=28 (cap 499 per litre) had the same: 35 percent less.
Its final freezing also gave the ice all 100 droplets per cm3 for any cloud left, and the source stage leaves a rounding
remainder of most clouds it has just frozen.

WRF's own words are compared with one accident of their arithmetic taken out (see cold_cloud_check.py): they remove 100
droplets per cm3 twice from a cloud that freezes in dry air, and rounding then decides which cells lose their ice
crystals.  The strict route keeps that; the default never had it."""
import hashlib
import re

import pytest

from test_thompson_real_column_host_parity import _run_tool


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return _run_tool(tmp_path_factory.mktemp("cold_cloud"), "cold_cloud_check.py")


def test_heavy_ice_falls_at_the_speed_of_its_capped_number(result):
    """-0.171 before."""
    assert abs(result["heavy"]["surface"]) < 1e-5, result
    assert abs(result["heavy"]["qi"]) < 1e-5, result


def test_heavy_ice_falls_at_the_speed_of_its_capped_number_in_wrf39(result):
    """-0.347 before."""
    assert abs(result["fork"]["surface"]) < 1e-5, result
    assert abs(result["fork"]["qi"]) < 1e-5, result


def test_a_rounding_remainder_of_cloud_gives_the_ice_no_droplets(result):
    """Ice number 0.17 percent high and 0.7 percent of the cells apart before; what is left is cloud that condenses on
    a trace, to which WRF gives no droplets at all."""
    assert abs(result["cloud"]["ni"]) < 1e-3, result
    assert result["cloud"]["ni_cells_apart"] < 5e-3, result


def test_the_strict_route_keeps_wrfs_negative_droplet_number(result):
    """WRF's words lose 3 percent of the ice crystals of these columns to it.  If this comes out near zero the strict
    column no longer carries WRF's arithmetic."""
    assert result["cloud"]["ni_of_wrfs_words"] < -0.01, result


#: The words of both units, comments and spacing left out: strict numerics' as they were before 3.0.20, but for one sentence of
#: 3.1 in the WRF 3.9 graupel fall-out: a column with a cell that is not finite is left as it is (it held the card for minutes).
#: A finite column takes no other path: one 18 s call of options 6, 8, 10, 28, NOAA's 28 and 900 on 3,072 columns gave the same bits in every array.
#: And one `const` fewer before the droplet number of the last cleanup, which THOMPSON_AA_COUNTS_ITS_DROPS (never defined in strict
#: numerics, as the end of the test asks) limits in the next lines.
STRICT_WORDS = {"thompson": "c42023b0a4f26b917165c3ba373cf7bc11356e40bab05750c7bfd559dc133e9b", "thompson_aerosol_sed": "85a1d0d7750129a977a34c08c17b799f71106c105f9de89607e97af71d50e3a2"}


def _words(source, macro="THOMPSON_STRICT_ICE_FALL"):
    """The tokens a build of ``source`` reads, with the lines ``macro`` decides settled; other conditionals stay."""
    source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.S)
    on, lines, stack = f"#define {macro} 1\n" in source, [], []         # stack: None for a conditional of another macro
    for line in source.replace(f"#define {macro} 1\n", "").split("\n"):
        word = line.split()[:2]
        if word[:1] in (["#ifdef"], ["#ifndef"], ["#if"]):
            stack.append((word[0] == "#ifdef") == on if word[1:] == [macro] else None)
            if stack[-1] is not None:
                continue
        elif word[:1] == ["#else"] and stack[-1] is not None:
            stack[-1] = not stack[-1]
            continue
        elif word[:1] == ["#endif"] and stack.pop() is not None:
            continue
        if False not in stack:
            lines.append(line)
    return " ".join("\n".join(lines).split())


@pytest.mark.parametrize("unit", STRICT_WORDS)
def test_strict_numerics_keeps_every_word_it_had(monkeypatch, unit):
    """THE BREAKAGE THIS PREVENTS (22 Dec 2026): GPUWM_NUMERICS=strict without GPUWM_WRF_EXACT runs these units as well, and
    the two corrections above first reached it: 29,000 values of 9,600 columns moved in one strict step."""
    from pathlib import Path
    from woof import numerics
    from woof.core import kernels
    switch, text = "#define THOMPSON_STRICT_ICE_FALL 1\n", (Path(kernels.__file__).parent / f"{unit}.cu").read_text(encoding="utf-8")
    assert hashlib.sha256(_words(switch + text).encode()).hexdigest() == STRICT_WORDS[unit]
    assert "0.95f *" in _words(text) and "0.95f *" not in _words(switch + text)
    # what each of the two loaders hands the compiler, in either mode
    cupy, handed = pytest.importorskip("cupy"), []

    def compiler(code, **_):
        handed.append(code)
        raise InterruptedError
    monkeypatch.setattr(cupy, "RawModule", compiler)
    for mode in ("strict", "fast"):
        monkeypatch.setattr(numerics, "_mode", mode)
        for load, more in ((kernels.load_module, ()), (kernels.load_module_int_defines, ((("THOMPSON_AA_WRF39", 1),),))):
            with pytest.raises(InterruptedError):
                getattr(load, "__wrapped__", load)(unit, *more)
            assert (switch in handed[-1]) == (mode == "strict"), (mode, load)
            assert mode == "fast" or "#define THOMPSON_AA_COUNTS_ITS_DROPS" not in handed[-1]

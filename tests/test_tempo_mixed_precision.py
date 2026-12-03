"""RunConfig ``tempo_precision = "mixed"`` (woof.core.tempo_mixed): selection and the source transform.

Experimental and opt-in.  What these CPU checks hold:

* the default is unchanged: with nothing named and the developer word unset (or ``0``) no TEMPO
  runtime selects the mixed column, and a strict process never does;
* strict numerics refuses a run that names ``"mixed"``, by name, as it refuses
  ``satmedmf_precision = "single"``; an unknown value and a value on a run without TEMPO are refused;
* the transform of both generations' headers keeps binary64 where the module says it does, keeps
  the closed limiters and the absent flag-off arrays of the headers it transforms, defines every
  entry point the runtime looks up, and refuses header drift by name instead of compiling a column
  nobody checked.
"""
from __future__ import annotations

import dataclasses
import re

import pytest

from woof.core import tempo_mixed as tm


def _kernel_source(version):
    from woof.core.tempo_runtime import kernel_dir
    return tm.kernel_source(kernel_dir(version))


def test_default_selects_nothing(monkeypatch):
    from woof import numerics
    monkeypatch.delenv(tm.WORD, raising=False)
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    assert tm.use_mixed(None) is False
    assert tm.use_mixed("auto") is False
    monkeypatch.setenv(tm.WORD, "0")
    assert tm.use_mixed(None) is False


def test_named_or_word_selects_mixed_in_fast_numerics(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.delenv(tm.WORD, raising=False)
    assert tm.use_mixed("mixed") is True
    monkeypatch.setenv(tm.WORD, "1")
    assert tm.use_mixed(None) is True and tm.use_mixed("auto") is True


def test_strict_refuses_named_mixed_and_ignores_the_word(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    monkeypatch.setenv(tm.WORD, "1")
    assert tm.use_mixed(None) is False
    with pytest.raises(ValueError, match="tempo_precision = 'mixed' is a fast-numerics option"):
        tm.use_mixed("mixed")


def test_unknown_value_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="tempo_precision must be one of"):
        tm.use_mixed("half")


def test_runconfig_default_and_refusals():
    from woof.config import RunConfig, validate_run_config
    field = {f.name: f for f in dataclasses.fields(RunConfig)}["tempo_precision"]
    assert field.default == "auto" and field.kw_only
    base = dataclasses.replace(RunConfig(12, 12, 8, 1000., 1000., 10000., 6., 60.), moist=True)
    assert validate_run_config(dataclasses.replace(base, mp_physics=900, tempo_precision="mixed")).tempo_precision == "mixed"
    with pytest.raises(ValueError, match="tempo_precision must be one of"):
        validate_run_config(dataclasses.replace(base, mp_physics=900, tempo_precision="single"))
    with pytest.raises(ValueError, match="does not execute it"):
        validate_run_config(dataclasses.replace(base, mp_physics=8, tempo_precision="mixed"))


def test_column_suite_offers_the_selector():
    from woof.core.mpas_column_suite import GENERATION_SELECTORS
    assert GENERATION_SELECTORS["tempo_precision"]["values"] == ("auto", "mixed")
    assert GENERATION_SELECTORS["tempo_precision"]["requires"] == ("microphysics_scheme", ("tempo",))


@pytest.mark.parametrize("version", ["v3.2.5", "v3.0.3"])
def test_transform_keeps_binary64_where_the_module_says(version):
    src = _kernel_source(version)
    assert "using mp_real = float;" in src and "using mp_acc = double;" in src
    assert "__constant__ TempoScalarsF tempo_kf;" in src and "__constant__ TempoScalarsD tempo_kd;" in src
    assert "struct TAccScalar" in src and "__ldg(&P.L->" in src
    # The software binary64 libm (glibc words) is not in the mixed column; binary64 uses the card's.
    assert '#include "../glibc_flt64.cuh"' not in src
    for name in ("calc_rslf", "calc_rsif", "koop_nucleation", "calc_gamma_p"):
        assert re.search(r"\bmp_acc\s+" + name + r"\s*\(", src), name
    assert "TAccPtr precip" in src and "TAccPtr frz_rain" in src
    assert "dc_b = (mp_real)pow(tmax(0.0, (mp_acc)xdc" in src
    # Every surface total in the work area is binary64.
    for name in ("rain_precip", "cloud_precip", "snow_liquid_equiv_precip", "frz_rain_precip"):
        assert f"TAccScalar {name};" in src, name


@pytest.mark.parametrize("version", ["v3.2.5", "v3.0.3"])
def test_transform_carries_the_header_fixes(version):
    """The closed limiters, the closed sedimentation and cloud fallout booked as rain are in the
    headers, so the mixed column has them; the flag-off arrays are absent as in the other kernels."""
    from woof.core.tempo_runtime import kernel_dir
    headers = "".join(p.read_text(encoding="utf-8") for p in sorted(kernel_dir(version).glob("*.cuh")))
    src = _kernel_source(version)
    assert src.count("rain_snow_closed_flag") == headers.count("rain_snow_closed_flag") > 0
    assert "if (C.rain_snow_closed_flag) W.rain_precip = W.rain_precip + W.cloud_precip;" in src
    kernel = src[src.index('extern "C" __global__ void tempo_columns('):]
    kernel = kernel[:kernel.index("\n}\n")]
    assert kernel.count("c.aerosolaware_flag ? TSP<mp_real>(") == 3
    assert kernel.count("c.hailaware_flag ? TSP<mp_real>(") == 2


def test_every_runtime_entry_point_is_defined():
    from woof.core.tempo_fast import ENTRY_POINTS
    for name in ENTRY_POINTS:
        assert re.search(r'extern "C" __global__ void ' + name + r"\(", tm.KERNEL), name


def test_the_mixed_column_is_never_asked_for_the_direct_writes():
    """The direct radius/reflectivity unpack exists only in the fast and binary64 kernels; asking the
    mixed module for it stopped every mixed run at its first microphysics call."""
    import inspect
    from woof.core import tempo
    from woof.core.tempo_fast import DIRECT_ENTRY_POINTS
    for name in DIRECT_ENTRY_POINTS:
        assert not re.search(r'extern "C" __global__ void ' + name + r"\(", tm.KERNEL), name
    src = inspect.getsource(tempo)
    assert 'not getattr(rt, "mixed", False)' in src


def test_header_drift_is_refused_by_name():
    """A transform anchor that no longer matches stops the build instead of compiling an unchecked
    column: here the Berry-Reinhardt line of warm_rain, edited."""
    from woof.core.tempo_runtime import kernel_dir
    text = (kernel_dir("v3.2.5") / "tempo_processes.cuh").read_text(encoding="utf-8")
    assert "dc_b = tempo_pow(" in text
    drifted = text.replace("dc_b = tempo_pow(", "dc_b = tempo_pow (", 1)
    with pytest.raises(ValueError, match="warm_rain autoconversion difference anchor"):
        tm._mixed_header(drifted, "tempo_processes.cuh")


def test_scalar_bank_order_is_the_blob_layout():
    from woof.core.tempo_runtime import blob_layout, kernel_dir
    for version in ("v3.2.5", "v3.0.3"):
        layout = blob_layout((kernel_dir(version) / "tempo_common.cuh").read_text(encoding="utf-8"))
        names, offsets = tm.scalar_names_and_offsets(layout)
        src = _kernel_source(version)
        bank = src[src.index("struct TempoScalarsD {"):]
        bank = bank[:bank.index("};")]
        assert re.findall(r"mp_acc (\w+);", bank) == names
        assert offsets == sorted(offsets) and len(set(offsets)) == len(offsets)

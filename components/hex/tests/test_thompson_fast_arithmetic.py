"""Compile the production arithmetic helpers without acquiring a GPU.

This checks the defect directly: fast multiply/add must be contractible,
while strict mode retains separate rounded operations and NaN payload tests.
It does not substitute for a column replay or forecast timing.
"""
import re

import pytest

from woof.hex import numerics
from woof.hex.mpasphys import thompson_v842 as thompson


def _compile_arithmetic(support, mode):
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    # Only the scalar helpers are needed to reproduce this compiler defect.
    support = support[:support.index("// MPAS physics_mmm/mp_radar.F90")]
    aliases = "\n".join(f"#define mpas_{name} {name}" for name in (
        "expf", "exp", "logf", "log", "log10f", "log10", "powf", "pow", "atan", "atanf"))
    source = aliases + "\n" + support + r'''
extern "C" __global__ void arithmetic(float* out, const float* a,
                                    const float* b, const float* c) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=tc_add(tc_mul(a[i],b[i]),c[i]);
}
'''
    program = nvrtc.createProgram(source, "thompson_arithmetic.cu", (), ())
    try:
        nvrtc.compileProgram(program, (
            "--gpu-architecture=compute_89",
            *numerics.options(thompson.COMPILE_OPTIONS, numerics=mode)))
        return nvrtc.getPTX(program).decode()
    finally:
        nvrtc.destroyProgram(program)


def test_fast_arithmetic_allows_fma(monkeypatch):
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    source = thompson.cuda_source(device_math_source="// arithmetic compiler check", max_levels=55)
    ptx = _compile_arithmetic(source, "fast")
    assert re.search(r"\bfma\.rn(?:\.ftz)?\.f32\b", ptx)


def test_strict_arithmetic_keeps_rounding_and_nan_payloads(monkeypatch):
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    source = thompson.cuda_source(device_math_source="// arithmetic compiler check", max_levels=55)
    ptx = _compile_arithmetic(source, "strict")
    assert "fma.rn" not in ptx
    assert "mul.rn.f32" in ptx
    assert "add.rn.f32" in ptx
    # Classification and payload quieting survive compilation in strict.
    assert "0x7FFFFFFF" in ptx or "2147483647" in ptx
    assert "0x400000" in ptx or "4194304" in ptx


@pytest.mark.parametrize("selected,process", [("strict", "fast"), ("fast", "strict")])
def test_offline_source_mode_overrides_process_mode(monkeypatch, selected, process):
    # A pack writes both modes in one process. Strict rows must not inherit
    # the default process's fast helpers, nor fast rows its strict helpers.
    monkeypatch.setattr(numerics, "mode", lambda: process)
    source = thompson.cuda_source(device_math_source="// offline pack", max_levels=55,
                                  workspace=True, numerics=selected)
    assert ("float r=__fadd_rn(a,b)" in source) == (selected == "strict")
    assert ("__forceinline__ float tc_add" in source) == (selected == "fast")


def test_offline_pack_records_matching_thompson_source_and_options(monkeypatch):
    from woof.hex.cuda_backend.aot_build import physics_inventory
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    for selected in ("strict", "fast"):
        rows = [row for row in physics_inventory(selected)
                if row["physics_family"] == "thompson_workspace"]
        # exact, WB3+WB8 to WB11, WB1+WB3+WB8 to WB11 variants, on the MPAS (55) and RRFS (59) level grids; fast: in both its forms
        assert len(rows) == (6 if selected == "strict" else 12)
        for row in rows:
            assert ("float r=__fadd_rn(a,b)" in row["source"]) == (selected == "strict")
            expected = "--fmad=false" if selected == "strict" else "--fmad=true"
            assert expected in row["options"]


def test_offline_pack_holds_the_thompson_aerosol_image_the_forecast_compiles(monkeypatch):
    """The regional default (hrrr-like-aerosol) runs mp_thompson_aerosols: its image must be in the pack.

    Before this row the inventory declared only mp_thompson, so every pack missed the default's microphysics
    and a fresh box compiled the whole column on one core at the first microphysics step."""
    from woof.hex.cuda_backend.aot import source_hash
    from woof.hex.cuda_backend.aot_build import _as_compiled, physics_inventory
    from woof.hex.mpasphys import resources_build as resources, thompson_aero_v842 as thompson_aero
    maths = resources.thompson_maths(resources._vendored_maths())
    for selected in ("strict", "fast"):
        rows = [row for row in physics_inventory(selected)
                if row["physics_family"] == "thompson_aero_workspace"]
        # exact and WB1+WB3+WB8 to WB11+WB14+WB15 on the MPAS (55) and RRFS (59) level grids; fast: in both its forms
        forms = ("strict",) if selected == "strict" else ("fast", "fast64")
        assert len(rows) == 4 * len(forms)
        # What _aero_module compiles in a process of that numerics (launch_driver's default workspace path).
        monkeypatch.setattr(numerics, "mode", lambda: selected)
        if selected == "fast":
            monkeypatch.setenv("GPUWM_FWD_SPEED", "1")      # what every front door sets in a default run
        keys = {row["module_key"] for row in rows}
        assert len(keys) == len(rows)
        for form, levels, fixes in ((f, n, c) for f in forms for n in (55, 59)
                                    for c in ((), ("WB1", "WB3", "WB8", "WB9", "WB10", "WB11", "WB14", "WB15"))):
            if form == "fast64":
                monkeypatch.setenv("WOOF_HEX_FAST_PHYSICS", "0")
            runtime = thompson_aero.cuda_source(device_math_source=maths, max_levels=levels, workspace=True,
                                                 corrections=fixes)
            # As it goes to the compiler: woof writes a unit's saturation fits for the cold on the way there.
            asked = {r["source"] for r in _as_compiled([{**rows[0], "source": runtime, "source_sha256": source_hash(runtime)}], selected)}
            held = [r for r in rows if r["source"] in asked]
            assert {r["source"] for r in held} == asked, (form, levels, fixes)
            row = held[0]
            assert row["module_key"] == "nvrtc.direct." + source_hash(row["source"])
            assert "static constexpr bool is_aerosol_aware = true;" in row["source"]
            assert list(row["options"]) == list(numerics.options(thompson.COMPILE_OPTIONS, numerics=selected))
        monkeypatch.undo()


def test_fast_phase_cleanup_keeps_rounded_products(monkeypatch):
    """The phase cleanup (module_mp_thompson.F:3552-3569) never contracts in fast numerics.

    Breakage (MPAS ECT, 2026-11-02): fused ``qcten - xrc*odt`` left the frozen cloud's residual
    xrc*(1 - fl(1/dt)*dt), negative at dt 1200 s, so the R1 clip removed it everywhere and fast hex lost
    cloud ice (qi -4.5 %, ni -5.2 % at 1 h) and failed the consistency test. Strict is unchanged.
    """
    strict = thompson.cuda_source(device_math_source="// check", max_levels=55, numerics="strict")
    fast = thompson.cuda_source(device_math_source="// check", max_levels=55, numerics="fast")
    assert "tc_mul_rn" not in strict
    cleanup = fast[fast.index("// MPAS module_mp_thompson.F:3552\n"):fast.index("// MPAS module_mp_thompson.F:3570\n")]
    assert cleanup.count("tc_mul_rn(") == 19 and "tc_mul(" not in cleanup
    support = fast[:fast.index("// MPAS physics_mmm/mp_radar.F90")] + thompson._ROUNDED_PRODUCT
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    aliases = "\n".join(f"#define mpas_{name} {name}" for name in (
        "expf", "exp", "logf", "log", "log10f", "log10", "powf", "pow", "atan", "atanf"))
    source = aliases + "\n" + support + r'''
extern "C" __global__ void cleanup(float* qcten, const float* xrc, float odt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    qcten[i]=tc_sub(qcten[i],tc_mul_rn(xrc[i],odt));
}
'''
    program = nvrtc.createProgram(source, "thompson_cleanup.cu", (), ())
    try:
        nvrtc.compileProgram(program, ("--gpu-architecture=compute_89",
                                       *numerics.options(thompson.COMPILE_OPTIONS, numerics="fast")))
        ptx = nvrtc.getPTX(program).decode()
    finally:
        nvrtc.destroyProgram(program)
    assert "fma.rn" not in ptx and re.search(r"\bmul\.rn(?:\.ftz)?\.f32\b", ptx)

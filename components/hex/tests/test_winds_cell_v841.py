"""reconstruct_winds_cell_v841_f32: the pinned per-level wind kernel with its sealed-geometry check made once per cell."""
from __future__ import annotations

import inspect

import pytest

from woof.hex import cuda_physics_prep_v841 as prep
from woof.hex import cuda_winds_cell_v841 as cell

_CHECK_END = "    if (geometry_changed) {\n        atomicExch(invalid, 1);\n        return;\n    }\n"
_CELL_COMMENT = "    // The sealed-geometry comparison runs in the cell's level-0 lane only.\n"


def _pinned_kernel() -> str:
    source = prep._CUDA_SOURCE
    start = source.index('extern "C" __global__ void reconstruct_winds_v841_f32(')
    return source[start:source.index('extern "C" __global__', start + 10)]


def _cell_kernel() -> str:
    source = cell._CUDA_SOURCE
    return source[source.index('extern "C" __global__ void reconstruct_winds_cell_v841_f32('):]


def test_cell_kernel_is_the_pinned_kernel_with_the_check_moved_to_level_zero():
    pinned = _pinned_kernel().replace("reconstruct_winds_v841_f32(", "reconstruct_winds_cell_v841_f32(")
    start = pinned.index("    bool geometry_changed =")
    end = pinned.index(_CHECK_END) + len(_CHECK_END)
    check = pinned[start:end].rstrip("\n").split("\n")
    expected = (pinned[:start] + "    if (k == 0) {\n" + "".join(f"    {line}\n" for line in check) + "    }\n"
                + pinned[end:])
    comment = "    // One lane per level/cell; each lane retains the original slot reduction.\n"
    expected = expected.replace(comment, comment + _CELL_COMMENT)
    assert _cell_kernel() == expected


def test_cell_module_has_the_preparation_helpers_and_no_other_text():
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    assert cell._CUDA_SOURCE.startswith(CUDA_FTZ_HELPERS)
    assert cell._CUDA_SOURCE[len(CUDA_FTZ_HELPERS):].lstrip("\n") == _cell_kernel()


@pytest.mark.parametrize("value, on", [(None, True), ("1", True), ("0", False), ("off", False), ("false", False)])
def test_switch(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv("WOOF_HEX_WINDS_CELL_CHECK", raising=False)
    else:
        monkeypatch.setenv("WOOF_HEX_WINDS_CELL_CHECK", value)
    assert cell.winds_cell_check_on() is on


def test_compiled_as_the_preparation_module():
    from woof.hex.mpasphys import compile_v842
    from woof.hex.mpasphys.rrfs import driver_rrfs
    from woof.hex import cuda_regional_forecast_v841 as regional
    for module in (compile_v842, driver_rrfs):
        assert "'hexcore.cuda_physics_prep_v841', 'hexcore.cuda_winds_cell_v841'" in inspect.getsource(module)
    assert cell.MODULE_KEY in regional.SELF_MANAGED_GARBAGE_MODULES


def test_resident_winds_dispatches_on_the_switch():
    from woof.hex.mpasphys import runtime_v842
    text = inspect.getsource(runtime_v842)
    assert "if winds_cell_check_on():\n                launch_reconstruct_winds_cell(self.physics_cache, wind_args)" in text
    assert "_launch(self.physics_cache, 'reconstruct_winds_v841_f32', shape[1], wind_args)" in text

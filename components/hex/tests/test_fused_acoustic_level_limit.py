# SPDX-License-Identifier: Apache-2.0
"""The fused acoustic column solve level limit: one constant, local arrays sized from it, deeper columns on the four kernels."""
import re

from woof.hex import cuda_acoustic_v841 as acoustic
from woof.hex import cuda_regional_v841 as regional


def test_the_limit_selects_the_four_kernels_past_it(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_FUSED_COL_SOLVE", raising=False)
    limit = acoustic.FUSED_COLUMN_MAX_LEVELS
    assert acoustic.fused_column_solve_enabled(55)
    assert acoustic.fused_column_solve_enabled(limit)
    assert not acoustic.fused_column_solve_enabled(limit + 1)
    monkeypatch.setenv("WOOF_HEX_FUSED_COL_SOLVE", "0")
    assert not acoustic.fused_column_solve_enabled(55)


def _local_array(source, kernel):
    body = source[source.index(kernel):]
    body = body[:body.index("extern \"C\"", 10) if "extern \"C\"" in body[10:] else len(body)]
    found = re.findall(r"float rwp\[(\d+)\];", body)
    assert len(found) == 1, (kernel, found)
    return int(found[0])


def test_each_fused_kernel_holds_exactly_the_limit_plus_one_interfaces():
    limit = acoustic.FUSED_COLUMN_MAX_LEVELS
    sources = {
        (module.__name__, name): getattr(module, name)
        for module in (acoustic, regional)
        for name in dir(module)
        if isinstance(getattr(module, name), str) and "acoustic_column_solve_fused" in getattr(module, name)
    }
    kernels = {"acoustic_column_solve_fused_v841": None, "acoustic_column_solve_fused_regional_v841": None}
    for text in sources.values():
        for kernel in kernels:
            if f"void {kernel}(" in text:
                kernels[kernel] = _local_array(text, f"void {kernel}(")
    assert kernels == {kernel: limit + 1 for kernel in kernels}, kernels

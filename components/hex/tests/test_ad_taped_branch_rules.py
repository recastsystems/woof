# SPDX-License-Identifier: Apache-2.0
"""The compiled reverse's FCT limiters (experimental, opt-in): each taped rule takes the clamp, positivity and
flux-sign branches from the forward's float output, as its tangent and its gather reverse do. No card: the rules'
sources and the engine's table are read as text. The card member, on real launch arguments, is
test_ad_compiled_reverse_gpu.py::test_each_branch_kernels_taped_rule_is_its_gather_on_real_launch_arguments."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import woof.hex

PKG = Path(woof.hex.__file__).resolve().parent / "ad" / "compiled"
KERNELS = PKG / "kernels"


def _branch_table() -> dict[str, tuple[int, ...]]:
    tree = ast.parse((PKG / "engine.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_FWD_BRANCH_OUT_INDICES":
            return ast.literal_eval(node.value)
    raise AssertionError("engine.py has no _FWD_BRANCH_OUT_INDICES")


def _signature(source: str, kernel: str) -> str:
    m = re.search(r"void\s+" + re.escape(kernel) + r"\s*\((.*?)\)\s*\{", source, re.S)
    assert m, f"{kernel} not found"
    return m.group(1)


def test_every_branch_kernels_taped_rule_takes_the_forward_outputs():
    """Real 120 km launch arguments (2026-11-30): the taped rules of fct_horizontal_low_order_scale_elem_v841 and
    fct_finish_elem_v841 recomputed their branches in double and parted from their gather reverses by 3.5e-02 and
    7.2e-03 (the gather reverses are the transposes of the tangents to 2.8e-15); the whole-step check of each gather
    against its taped rule failed at 1.22e-02. Each taped rule now reads the forward's outputs its tangent reads."""
    table = _branch_table()
    assert table, "no branch kernels"
    ad_src = (KERNELS / "generated" / "mpas_transport_v841_ad.cu").read_text()
    tl_src = (KERNELS / "generated" / "mpas_transport_v841_tl.cu").read_text()
    py_src = (KERNELS / "mpas_dycore_ad.py").read_text()
    bwd = py_src[py_src.index("def bwd_fn("):]
    bwd = bwd[:bwd.index("return AdKernelEntry(")]
    for name, outs in table.items():
        tl_words = re.findall(r"const float\*\s*_ad_fwd_\w+", _signature(tl_src, f"{name}_tl"))
        ad_words = re.findall(r"const float\*\s*_ad_fwd_\w+", _signature(ad_src, f"{name}_ad"))
        assert len(tl_words) == len(outs), (name, tl_words)
        assert len(ad_words) == len(outs), f"{name}: its taped rule takes {len(ad_words)} forward outputs, not {len(outs)}"
        assert f'name == "{name}"' in bwd, f"{name}: the taped call passes it no forward outputs"
        i = bwd.index(f'name == "{name}"')
        ends = [j for j in (bwd.find('name == "', i + 1), bwd.find("fn(grid, block", i)) if j > 0]
        branch = bwd[i:min(ends)]
        for oi in outs:
            assert f"fwd_outputs[{oi}]" in branch, (name, oi)


def test_the_taped_rules_keep_their_own_branches_when_called_without_the_forward():
    """Without the forward's outputs (a null pointer) each rule keeps its own clamp, as before."""
    ad_src = (KERNELS / "generated" / "mpas_transport_v841_ad.cu").read_text()
    for name in ("fct_horizontal_low_order_scale_elem_v841", "fct_finish_elem_v841"):
        body = ad_src[ad_src.index(f"void {name}_ad("):]
        body = body[:body.index('extern "C"')] if 'extern "C"' in body else body
        assert "!= nullptr" in body and "mpas_max(0.0f" in body, name

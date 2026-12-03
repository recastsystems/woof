"""The map-factor acoustic handlers are wired to the kernels a projected domain launches.

Breakage this prevents: a real regional domain (Lambert, polar or Mercator:
any map factor that is not 1) launches ``advance_mu_th_msf`` and
``advance_w_phi_msf`` in place of ``advance_mu_th`` and ``advance_w_phi``.
Every test of the regional adjoint before these handlers ran on boxes with map
factor 1, which never launch them, so on a real domain the adjoint stopped at
the first acoustic substep (or, in an engine that carries on, the tangent did
not move through them).  The handlers read their launch arguments by position:
a table that drifts from the kernel's signature in acoustic.cu would read the
wrong arrays, and a recorder that does not know a kernel's outputs carries
stale cotangents past it.  No card is needed here; tests/test_ad_regional_msf_gpu.py
holds the derivative itself (tests 1 to 4 on the card).
"""
import ast
import re
from pathlib import Path

import numpy as np

from woof.ad.regional.cases import CASES, map_factors
from woof.ad.regional.recorder import DEFAULT_OUT_INDICES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "woof" / "core" / "kernels" / "acoustic.cu").read_text(encoding="utf-8")
HANDLERS_PY = ROOT / "woof" / "ad" / "regional" / "families" / "acoustic_adv" / "handlers.py"
TOOL = ROOT / "tools" / "ad" / "regional" / "msf_kernel_check.py"


def kernel_signature(name):
    """(names, writable) of a kernel's default-build parameters, from acoustic.cu (no WRF-exact ones)."""
    m = re.search(r"\bvoid\s+" + name + r"\s*\(", SOURCE)
    depth, k = 1, m.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(SOURCE[k], 0)
        k += 1
    params = re.sub(r"//[^\n]*", "", SOURCE[m.end():k - 1])
    params = re.sub(r"#if GPUWM_WRF_EXACT\b.*?#endif", "", params, flags=re.S)
    names, writable = [], set()
    for p in (x.strip() for x in params.split(",") if x.strip()):
        nm = re.findall(r"[A-Za-z_]\w*", p)[-1]
        names.append(nm)
        if "*" in p and "const" not in p.split("*")[0]:
            writable.add(nm)
    return tuple(names), writable


def test_registered_outputs_are_the_kernels_written_arguments():
    for name in ("advance_mu_th_msf", "advance_w_phi_msf"):
        names, writable = kernel_signature(name)
        assert {names[i] for i in DEFAULT_OUT_INDICES[name]} == writable, name


def test_the_map_factor_kernels_are_the_flat_ones_plus_the_map_factor_arguments():
    msf, _ = kernel_signature("advance_mu_th_msf")
    flat, _ = kernel_signature("advance_mu_th")
    assert tuple(n for n in msf if n not in ("msft", "msfu", "msfv")) == flat
    assert msf.index("msft") == flat.index("mub2d") + 1
    msf, _ = kernel_signature("advance_w_phi_msf")
    flat, _ = kernel_signature("advance_w_phi")
    assert tuple(n for n in msf if n != "msft") == flat
    assert msf.index("msft") == flat.index("moist_cq") + 1


def test_the_kernel_check_tool_reads_the_same_signatures():
    tool = TOOL.read_text(encoding="utf-8")
    assert "session.load_handlers()" in tool and "def kernel_signature" in tool


def _registry():
    tree = ast.parse(HANDLERS_PY.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            out[node.targets[0].id] = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    return out


def test_both_directions_and_the_outputs_are_registered():
    reg = _registry()
    for table in ("HANDLERS", "JVP_HANDLERS"):
        assert {"advance_mu_th_msf", "advance_w_phi_msf"} <= reg[table], table


def test_the_projected_built_in_case_has_map_factors_that_are_not_one():
    case = CASES["storm32-msf"]
    assert case.map_factor > 0 and (case.nx, case.ny) == (32, 32)
    msft, msfu, msfv = map_factors(case.ny, case.nx, case.map_factor)
    assert msft.shape == (32, 32) and msfu.shape == (32, 33) and msfv.shape == (33, 32)
    for m in (msft, msfu, msfv):
        assert 1.0 < float(m.min()) and float(m.max()) < 1.06 and float(m.max() - m.min()) > 0.02
    assert all(np.all(m == 1.0) for m in map_factors(8, 8, 0.0))
    assert all(c.map_factor == 0.0 for n, c in CASES.items() if n != "storm32-msf")


def test_the_aggregate_radiation_spelling_of_a_real_case_is_the_supported_suite():
    """The WRF-input door gives a real case ra_physics=4 with ra_lw/sw_physics left at -1.

    Breakage this prevents: the suite check read the split pair raw and
    refused every real case built through the WRF-input door
    (``ra_lw_physics=-1 is not supported``), although the engine runs
    RTE+RRTMGP on both streams there.
    """
    import dataclasses

    import pytest

    from woof.ad.regional.cases import CASES, case_config
    from woof.ad.regional.suite import RefusedOption, check_config
    cfg = case_config(CASES["storm32"])
    check_config(dataclasses.replace(cfg, ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1))
    with pytest.raises(RefusedOption, match="ra_lw_physics=1"):
        check_config(dataclasses.replace(cfg, ra_physics=1, ra_lw_physics=-1, ra_sw_physics=-1))


def test_the_held_grid_constants_of_the_map_factor_kernels_are_declared_by_their_names():
    # G2 leaves a declared constant unperturbed on both sides; an index that drifted from the kernel's
    # argument list would hold a field that carries a tangent instead
    import re
    from pathlib import Path

    import woof
    from woof.ad.regional.families.acoustic_adv.handlers import CONSTANT_ARGUMENTS
    src = (Path(woof.__file__).parent / "core" / "kernels" / "acoustic.cu").read_text(encoding="utf-8")
    want = {"advance_mu_th_msf": {"dnw", "rdnw", "fnm", "fnp", "c1h", "c2h", "msft", "msfu", "msfv"},
            "advance_w_phi_msf": {"rdn", "rdnw", "fnm", "fnp", "c1h", "c2h", "c1f", "c2f", "msft"}}
    for kernel, names in want.items():
        sig = re.search(r"void\s+" + kernel + r"\s*\((.*?)\)\s*\{", src, re.S).group(1)
        sig = re.sub(r"#if GPUWM_WRF_EXACT.*?#endif", "", sig, flags=re.S)
        sig = re.sub(r"//[^\n]*", "", sig)
        args = [re.findall(r"\w+", a)[-1] for a in sig.split(",")]
        assert {args[i] for i in CONSTANT_ARGUMENTS[kernel]} == names, (kernel, args)


"""Specialize the native MYNN-EDMF column kernel for the hrrrv5 options."""
import re
from collections.abc import Mapping

import numpy as np


_OPTIONS = {
    "f_qc": 1, "f_qi": 1, "f_qs": 1, "f_qoz": 0, "f_qnc": 1,
    "f_qni": 1, "f_qnifa": 1, "f_qnwfa": 1, "f_qnbca": 0,
    "spp_pbl": 0, "bl_mynn_tkeadvect": 0, "tke_budget": 0,
    "bl_mynn_cloudpdf": 2, "bl_mynn_mixlength": 1, "bl_mynn_closure": np.float32(2.6),
    "bl_mynn_edmf": 1, "bl_mynn_edmf_mom": 1, "bl_mynn_edmf_tke": 0,
    "bl_mynn_mixscalars": 0, "bl_mynn_mixaerosols": 1, "bl_mynn_mixnumcon": 0,
    "bl_mynn_cloudmix": 1, "bl_mynn_mixqt": 0, "bl_mynn_edmf_dd": 0,
    "bl_mynn_ess": 0, "bl_mynn_diags2d": 0, "bl_mynn_diags3d": 0, "mix_chem": 0,
}

_ENTRY = 'extern "C" __global__ void rrfs_mynnedmf_run_l1('
_COLUMN = 'template<int MYNN_LANES> __device__ __forceinline__ void rrfs_mynnedmf_column('
_LANE_SYNC = "{ __syncwarp(lane_mask); }"
_LANE_BCAST = re.compile(r"(mynn_lane_bcast\([^\n]+)\{ return __shfl_sync[^\n]+\}")
_TRIDIAG2 = re.compile(
    r"(__device__ __noinline__ void f_tridiag2\([^\n]*\) \{\n).*?\n\}"
    r"(?=\n//[^\n]*\n__device__ __noinline__ void f_tridiag3\()",
    re.DOTALL,
)
_TRIDIAG2_CARRY = """MynnFrame mynn_frame(arena);
a.rebase({1});
b.rebase({1});
c.rebase({1});
d.rebase({1});
x.rebase({1});
MynnArray<float, 1> cp1 = mynn_array<float, 1, mynn_tile>(arena, {1}, {kte});
// The callers pass separate coefficient and solution arrays. Keep the
// forward right-hand side in the solution buffer until the backward pass.
float cupper = r6_div(c(1), b(1));
float rhs = r6_div(d(1), b(1));
cp1(1) = cupper;
x(1) = rhs;
for (int k = 2; k <= kte; ++k) {
    const float lower = a(k);
    const float pivot = r6_sub(b(k), r6_mul(cupper, lower));
    cupper = r6_div(c(k), pivot);
    rhs = r6_div(r6_sub(d(k), r6_mul(rhs, lower)), pivot);
    cp1(k) = cupper;
    x(k) = rhs;
}
for (int k = kte - 1; k >= 1; --k) {
    rhs = r6_sub(x(k), r6_mul(cp1(k), rhs));
    x(k) = rhs;
}
}"""
KERNEL = "rrfs_mynnedmf_run_hrrrv5_columns"


def matches(values: Mapping) -> bool:
    """Check the exact scalar options after conversion to their CUDA types."""
    for name, expected in _OPTIONS.items():
        value = values.get(name)
        if value is None and name == "mix_chem":
            continue  # The native optional argument defaults to false.
        if value is None or type(expected)(value) != expected:
            return False
    return True


def specialize(source: str) -> str:
    """Keep the column indexing, arithmetic, array extents and runtime options."""
    preamble, _, entries = source.partition(_ENTRY)
    prefix, marker, column = preamble.partition(_COLUMN)
    signature, opening, body = column.partition(") {\n")
    if not (entries and marker and opening):
        raise ValueError("The native MYNN entry or column body changed")

    parameters = signature.split(",")
    present = {parameter.rsplit(" ", 1)[-1] for parameter in parameters}
    if missing := _OPTIONS.keys() - present:
        raise ValueError(f"Missing MYNN kernel scalar parameters: {sorted(missing)}")
    runtime_parameters = []
    constants = ["constexpr int MYNN_LANES = 1;"]
    for parameter in parameters:
        kind, name = parameter.rsplit(" ", 1)
        if name in _OPTIONS:
            runtime_parameters.append(kind + " /* " + name + " */")
            value = str(_OPTIONS[name]) + ("f" if kind == "float" else "")
            constants.append(f"constexpr {kind} {name} = {value};")
        else:
            runtime_parameters.append(parameter)

    # The specialized column belongs to a single thread. Its barriers and
    # broadcasts formerly exchanged values within a column's lane group.
    if prefix.count(_LANE_SYNC) != 1:
        raise ValueError("The native MYNN warp barrier changed")
    prefix = prefix.replace(_LANE_SYNC, "{}")
    prefix, replaced = _LANE_BCAST.subn(r"\1{ return v; }", prefix)
    if replaced != 4:
        raise ValueError("The native MYNN lane broadcasts changed")

    # Carry the preceding coefficients and solution in registers. Reuse the
    # output for the forward right-hand side before each level is overwritten.
    prefix, replaced = _TRIDIAG2.subn(lambda match: match[1] + _TRIDIAG2_CARRY, prefix)
    if replaced != 1:
        raise ValueError("The native MYNN tridiagonal solver changed")

    return (prefix + f'extern "C" __global__ MYNN_L4_REGS void {KERNEL}('
            + ",".join(runtime_parameters) + opening + "\n".join(constants) + "\n" + body)

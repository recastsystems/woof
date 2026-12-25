"""Byte-gated stage-fusion candidates, separate from the executor.

These candidates preserve the installed kernels' float expressions. Omega's
temporary divergence parking can become thread-local, and flux divergence can
start its accumulator at the RK zero value instead of reading a zeroed field.
No candidate is a forecast qualification.

The members stay the outermost axis. A layout with the members innermost once
stood beside this one; with an open x edge its advection differed from single
runs in the last place (4 of 169 device tests on an RTX 4090, 4 and 10
members), no route selected it, and it was removed.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re
from types import MappingProxyType

import numpy as np

from woof.ensemble.batch_kernel import (
    BatchKernelUnsupported, KernelSpec, _close, _masked,
    prepare_batch_source_launch,
)

_TPB = 128
LAYOUT_TRIALS = ("none", "outermost")
_FIELD_HELPERS = {
    "xface_cell_open": "q", "xface_cell_per": "q",
    "yface_cell_open": "q", "yface_cell_per": "q",
    "zface_half": "q", "zface_w_centered": "w", "w_lid_velocity": "flux",
}


@dataclass(frozen=True)
class TrialLaunch:
    """A prepared launch with evidence of its changed storage operations."""

    operation: object
    metadata: object

    def __call__(self):
        return self.operation()

    @property
    def binding_receipt(self):
        return getattr(self.operation, "binding_receipt", None)


def _trial(operation, **metadata):
    return TrialLaunch(operation, MappingProxyType(metadata))


def _resources(source, spec, binding_members, launch):
    from woof.ensemble.batch_kernel import _compiled_source
    kernel = _compiled_source(source, spec, binding_members,
                              launch.binding_receipt["audit_options"])[0]
    return dict(kernel.attributes)


def _rewrite_subscripts(text, pointers, transform):
    """Change only addresses, with balanced brackets and no pointer escape."""
    masked = _masked(text)
    edits = []
    for name in pointers:
        for match in re.finditer(r"\b" + re.escape(name) + r"\s*\[", masked):
            start = masked.index("[", match.start(), match.end())
            end = _close(masked, start, "[", "]")
            edits.append((match.start(), end + 1,
                          transform(name, text[start + 1:end])))
    edits.sort()
    previous = 0
    result = []
    for start, end, replacement in edits:
        if start < previous:
            raise BatchKernelUnsupported("nested member-pointer loads need a separate address audit")
        result.extend((text[previous:start], replacement))
        previous = end
    result.append(text[previous:])
    return "".join(result)


def _local_divergence_operation(operation, nz):
    """Retain every Omega float operation and replace its scratch addresses."""
    stores = "ww[(k + 1) * ncol + col] = divv;"
    reads = "const T divv = ww[at];"
    loops = ("for (int k = 0; k < nz; ++k) {",
             "for (int k = 1; k < nz; ++k) {")
    if (operation.count(stores) != 1 or operation.count(reads) != 1
            or any(operation.count(loop) != 1 for loop in loops)):
        raise BatchKernelUnsupported(
            "Omega parking/loop structure changed; the temporary level ownership needs a new audit")
    result = operation.replace(stores, "__trial_divv[k] = divv;")
    result = result.replace(reads, "const T divv = __trial_divv[k - 1];")
    for loop in loops:
        result = result.replace(loop, "#pragma unroll\n" + loop.replace("k < nz", f"k < {nz}"))
    return f"T __trial_divv[{nz}];\n" + result


def omega_trial_source(nz, members, *, has_msf=False, cache_shared=False):
    """Build a closed Omega candidate from the installed factory operation.

    The local array is a proposed byte reduction. Compiler local-memory spills
    can add traffic and must be measured before claiming reduced DRAM bytes.
    Shared coefficient staging is block-local and carries no member reduction.
    """
    from woof.ensemble.batch_fluxes import _raw_source, _checked_operation
    from woof.ensemble.batch_kernel import _members
    members = _members(members)
    if isinstance(nz, bool) or not isinstance(nz, (int, np.integer)) or nz < 1:
        raise ValueError("nz must be a positive integer")
    nz = int(nz)
    source, spec, names = _raw_source("omega", bool(has_msf))
    operation = _checked_operation("omega", bool(has_msf))
    if members == 1:
        return source, spec, names
    replacement = _local_divergence_operation(operation, nz)
    if cache_shared:
        staging = (
            f"__shared__ float __trial_coefficients[{2 * nz}];\n"
            f"for (unsigned int at = threadIdx.x; at < {nz}u; at += blockDim.x) {{\n"
            "  __trial_coefficients[at] = dnw[at];\n"
            f"  __trial_coefficients[{nz}u + at] = c1h[at];\n"
            "}\n__syncthreads();\n"
            "dnw = __trial_coefficients;\n"
            f"c1h = __trial_coefficients + {nz};\n")
        # All block threads stage before the scalar-size guard. The values are
        # immutable shared coefficients, never data from another member.
        entry = source.index("{", source.index("extern \"C\" __global__"))
        source = source[:entry + 1] + "\n" + staging + source[entry + 1:]
    if source.count(operation) != 1:
        raise BatchKernelUnsupported("Omega operation is no longer one contiguous factory body")
    source = source.replace(operation, replacement)
    spec = KernelSpec("ensemble_layout_trials", spec.entry, spec.pointers, spec.options)
    return source, spec, names


def prepare_omega_trial(ru, rv, ww, dnw, c1h, *, dx, dy, has_msf=False,
                        msft=None, cache_shared=False):
    """Bind local-divergence Omega."""
    from woof.ensemble.batch_fluxes import (
        _cuda_array, _shared, _separate, _scalar_index_limit, _wrf_reciprocal,
        _logical, prepare_omega_columns,
    )
    for name, array in (("ru", ru), ("rv", rv), ("ww", ww)):
        _cuda_array(array, name, 4)
    members, nz, ny, nxp1 = map(int, ru.shape)
    expected = ((members, nz, ny + 1, nxp1 - 1),
                (members, nz + 1, ny, nxp1 - 1))
    nx = nxp1 - 1
    if nx < 1 or tuple(rv.shape) != expected[0] or tuple(ww.shape) != expected[1]:
        raise ValueError("Omega inputs need the complete compatible C-grid/member shapes")
    _shared(dnw, "dnw", (nz,))
    _shared(c1h, "c1h", (nz,))
    has_msf = _logical(has_msf, "has_msf")
    inputs = [("ru", ru), ("rv", rv), ("dnw", dnw), ("c1h", c1h)]
    if has_msf:
        _shared(msft, "msft", (ny, nx))
        inputs.append(("msft", msft))
    _separate(ww, inputs)
    _scalar_index_limit(max(ru.size, rv.size, ww.size) // members)
    if members == 1:
        original = prepare_omega_columns(
            ru, rv, ww, dnw, c1h, dx=dx, dy=dy, has_msf=has_msf, msft=msft)
        return _trial(original, candidate="omega", members=1,
                      n1_original_factory=True, removed_logical_global_bytes=0)
    rdx, rdy = _wrf_reciprocal(dx, "dx"), _wrf_reciprocal(dy, "dy")
    source, spec, _ = omega_trial_source(
        nz, members, has_msf=has_msf, cache_shared=cache_shared)
    args = [ru, rv, dnw, c1h]
    strides = {"ru": ru.strides[0], "rv": rv.strides[0], "ww": ww.strides[0],
               "dnw": 0, "c1h": 0}
    if has_msf:
        args.append(msft)
        strides["msft"] = 0
    args += [rdx, rdy, np.int32(nz), np.int32(ny), np.int32(nx), ww, np.int32(ny * nx)]
    launch = prepare_batch_source_launch(
        source, spec, members, ((ny * nx + _TPB - 1) // _TPB,),
        (_TPB,), tuple(args), pointer_strides=strides)
    return _trial(launch, candidate="omega_local_divergence",
                  members=members, shared_coefficients_cached=bool(cache_shared),
                  n1_original_factory=False, source_sha256=sha256(source.encode()).hexdigest(),
                  kernel_attributes=_resources(source, spec, members, launch),
                  removed_logical_global_bytes=4 * (2 * nz - 1) * members * ny * nx,
                  byte_limit="address traffic removed; local spills and cache traffic require counters")


def _helper_calls(text, member_pointers):
    """Audit every member pointer use against direct loads and known helpers."""
    masked = _masked(text)
    allowed = set()
    calls = []
    for name in _FIELD_HELPERS:
        for match in re.finditer(r"\b" + name + r"\s*\(", masked):
            start = masked.index("(", match.start(), match.end())
            end = _close(masked, start, "(", ")")
            first = re.match(r"\s*([A-Za-z_]\w*)\s*,", masked[start + 1:end])
            if first is None or first[1] not in member_pointers:
                raise BatchKernelUnsupported(f"{name} field pointer is no longer a direct member argument")
            allowed.add(start + 1 + first.start(1))
            calls.append((end, name))
    for name in member_pointers:
        for match in re.finditer(r"\b" + name + r"\b", masked):
            after = masked[match.end():].lstrip()
            if not after.startswith("[") and match.start() not in allowed:
                raise BatchKernelUnsupported(
                    f"member pointer {name} escapes the direct-index/known-helper call graph")
    return calls


def _helper_definition(source, name):
    masked = _masked(source)
    match = re.search(r"__device__\s+__forceinline__\s+real\s+" + name + r"\s*\(", masked)
    if match is None:
        raise BatchKernelUnsupported(f"member helper {name} definition changed")
    start = masked.index("(", match.start(), match.end())
    end = _close(masked, start, "(", ")")
    body_start = masked.index("{", end)
    body_end = _close(masked, body_start, "{", "}")
    return match.start(), start, end, body_start, body_end


def _stencil_cpp_arms(body):
    """Split the two numerical arms without mistaking nested order clauses.

    Each arm owns its bounds guard and exit stores. Horizontal-order
    specializations add nested #if/#else directives inside those arms;
    splitting every #else formerly refused every fused production launch.
    """
    depth = 0
    outer = []
    for match in re.finditer(r"^[ \t]*#(if|ifdef|ifndef|elif|else|endif)\b[^\n]*", body, re.M):
        kind = match.group(1)
        if kind in ("if", "ifdef", "ifndef"):
            if depth == 0:
                outer.append(match)
            depth += 1
        elif kind == "endif":
            depth -= 1
            if depth < 0:
                raise BatchKernelUnsupported("stencil CPP directives are unbalanced")
            if depth == 0:
                outer.append(match)
        elif depth == 1:
            outer.append(match)
    if (depth or [m.group(1) for m in outer] != ["if", "else", "endif"]
            or not outer[0].group().startswith("#if GPUWM_WRF_EXACT_C_ADVECTION")):
        raise BatchKernelUnsupported("stencil CPP arm topology changed; numerical exits need a new audit")
    parts = []
    end = 0
    for match in outer:
        parts.extend((body[end:match.start()], body[match.start():match.end()]))
        end = match.end()
    parts.append(body[end:])
    return parts


def flux_trial_source(source, spec, members, *, zero_tendency=False):
    """Transform one complete advection entry.

    Float math text remains unchanged. The fused RK zero changes accumulator
    storage to one thread-local FP32 value and stores on every numerical exit.
    All source changes are that storage.
    """
    from woof.ensemble.batch_kernel import _entry_parts, _members
    members = _members(members)
    if members == 1:
        return source
    if spec.module != "advection" or spec.entry not in (
            "flux_div_scalar", "flux_div_u", "flux_div_v", "flux_div_w"):
        raise BatchKernelUnsupported("the stencil trial only audits the four flux-divergence entries")
    declaration, _, _, body_start, body_end, _, _, _ = _entry_parts(source, spec)
    body = source[body_start + 1:body_end]
    member_pointers = tuple(p.name for p in spec.pointers if p.role == "member")
    _helper_calls(body, member_pointers)
    if re.search(r"\b(?:__syncthreads|__syncwarp|atomic\w*|__shfl\w*)\b", _masked(body)):
        raise BatchKernelUnsupported("the stencil holds a collective; its block membership needs a new audit")
    first_entry = re.search(r'extern\s+"C"\s+__global__\s+void\s+flux_div_scalar', source)
    if first_entry is None:
        raise BatchKernelUnsupported("advection helper prefix no longer precedes its scalar entry")
    prefix = source[:first_entry.start()]
    if spec.entry == "flux_div_w":
        lo, _, _, _, hi = _helper_definition(source, "w_lid_velocity")
        prefix += source[lo:hi + 1] + "\n"
    if zero_tendency:
        nys = "(ny + 1)" if spec.entry == "flux_div_v" else "ny"
        nxs = "(nx + 1)" if spec.entry == "flux_div_u" else "nx"
        index = f"(static_cast<unsigned long long>(k) * {nys} + j) * {nxs} + i"
        store = f"tend_out[{index}] = __trial_tendency;"
        arms = _stencil_cpp_arms(body)
        for at in (2, 4):
            arm = arms[at]
            guard = re.search(r"if \(i >= [^\n]+\) return;", _masked(arm))
            if guard is None:
                raise BatchKernelUnsupported("stencil bounds guard changed; off-grid stores cannot be inferred")
            tail = arm[guard.end():]
            tail = _rewrite_subscripts(tail, ("tend_out",), lambda name, index: "__trial_tendency")
            tail = re.sub(r"\breturn\s*;", "{ " + store + " return; }", tail)
            arms[at] = arm[:guard.end()] + "\n    real __trial_tendency = 0.0f;\n" + tail + "\n" + store + "\n"
        body = "".join(arms)
    # _entry_parts starts at __global__, after the original C linkage. Keep
    # the plain entry symbol that RawModule.get_function requests.
    return prefix + 'extern "C" ' + source[declaration:body_start + 1] + body + "}\n"


def prepare_flux_div_trial(field, ru, rv, rw, tend, spacing, fnm, fnp, msf, *,
                           dx, dy, stagger="", open_x=False, open_y=False,
                           has_msf=False, spec=False, zero_tendency=False,
                           vorder=3, horder=5, theta_offset=False):
    """Bind the closed stencil and optional adjacent RK-zero fusion.

    With fusion, omit this field's row from the external RK tendency zero. The
    trial overwrites its prior tendency with exactly the zero-plus-advection
    value. Other slow RHS contributions must remain after this launch.
    ``vorder`` is the field's WRF vertical order (3 or 5), the trailing
    argument of the audited entry, as ``prepare_flux_div`` passes it.
    """
    from woof.ensemble import batch_operators as operators
    from woof.ensemble.batch_fluxes import _cuda_array
    if stagger not in operators._FLUX_SPECS:
        raise ValueError("advection staggering must be '', 'x', 'y' or 'z'")
    if vorder not in (3, 5):
        raise ValueError("advection vorder must be 3 or 5 (the WRF vert_order ladders the kernel carries)")
    for name, array in (("field", field), ("ru", ru), ("rv", rv), ("rw", rw), ("tend", tend)):
        _cuda_array(array, name, 4)
    members, nlev, nys, nxs = map(int, field.shape)
    nz, ny, nx = nlev - int(stagger == "z"), nys - int(stagger == "y"), nxs - int(stagger == "x")
    if min(nz, ny, nx) < 1:
        raise ValueError("advection staggering leaves no mass-point spatial core")
    shapes = ((members, nz, ny, nx + 1), (members, nz, ny + 1, nx),
              (members, nz + 1, ny, nx), tuple(field.shape))
    for (name, array), shape in zip((("ru", ru), ("rv", rv), ("rw", rw), ("tend", tend)), shapes):
        if tuple(array.shape) != shape:
            raise ValueError(f"{name} needs the complete member/C-grid shape {shape}")
    kernel_spec = operators._FLUX_SPECS[stagger]
    field_name, spacing_name = kernel_spec.pointers[0].name, kernel_spec.pointers[5].name
    for name, profile in ((spacing_name, spacing), ("fnm", fnm), ("fnp", fnp)):
        operators._shared_profile(profile, name, nz)
    operators._cuda_float32(msf, "msf")
    if msf.shape != (nys, nxs):
        raise ValueError("msf needs the target field's shared two-dimensional staggering")
    operators._separate_output(tend, ((field_name, field), ("ru", ru), ("rv", rv),
                                     ("rw", rw), (spacing_name, spacing), ("fnm", fnm),
                                     ("fnp", fnp), ("msf", msf)))
    if (open_x and nx < operators.FIFTH_ORDER_STENCIL_AXIS
            or open_y and ny < operators.FIFTH_ORDER_STENCIL_AXIS):
        raise ValueError("open advection needs axis >= 7 so boundary degrade bands do not overlap")
    dx, dy = operators._finite(dx, "dx"), operators._finite(dy, "dy")
    if dx <= 0 or dy <= 0:
        raise ValueError("advection spacing must be positive")
    if members == 1:
        original = operators.prepare_flux_div(
            field, ru, rv, rw, tend, spacing, fnm, fnp, msf, dx=dx, dy=dy, stagger=stagger,
            open_x=open_x, open_y=open_y, has_msf=has_msf, spec=spec, vorder=vorder,
            horder=horder, theta_offset=theta_offset)
        def scalar():
            if zero_tendency:
                tend.fill(0)
            original()
        return _trial(scalar, candidate="advection", members=1,
                      n1_original_entry=True, zero_tendency=bool(zero_tendency),
                      removed_logical_global_bytes=0)
    from woof.core.kernel_shape import shape_defines, specialize_source
    source = specialize_source("advection", _order_source(
                                   operators.advection_order_defines(
                                       horder, theta_offset=theta_offset, stagger=stagger)),
                               shape_defines("advection", kernel_spec.entry, (nz, ny, nx)))
    source = flux_trial_source(source, kernel_spec, members, zero_tendency=zero_tendency)
    trial_spec = KernelSpec("ensemble_layout_trials", kernel_spec.entry,
                            kernel_spec.pointers, kernel_spec.options)
    args = (field, ru, rv, rw, tend, spacing, fnm, fnp, msf,
            operators._kernel_scalar(1.0 / dx, "inverse dx"),
            operators._kernel_scalar(1.0 / dy, "inverse dy"),
            np.int32(nz), np.int32(ny), np.int32(nx), np.int32(open_x),
            np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder))
    grid = ((nxs + _TPB - 1) // _TPB, nys, nlev)
    strides = {name: array.strides[0] for name, array in
               ((field_name, field), ("ru", ru), ("rv", rv), ("rw", rw), ("tend_out", tend))}
    strides.update({spacing_name: 0, "fnm": 0, "fnp": 0, "msf": 0})
    launch = prepare_batch_source_launch(
        source, trial_spec, members, grid, (_TPB, 1, 1), args, pointer_strides=strides)
    active_levels = nlev - (1 + int(nz < 2) if stagger == "z" else 0)
    return _trial(launch, candidate="flux_divergence", members=members,
                  staggering=stagger, zero_tendency=bool(zero_tendency),
                  n1_original_entry=False, source_sha256=sha256(source.encode()).hexdigest(),
                  kernel_attributes=_resources(source, trial_spec, members, launch),
                  removed_logical_global_bytes_upper_bound=(
                      8 * members * active_levels * nys * nxs if zero_tendency else 0),
                  byte_limit="zero write/prior read bound; excluded points retain zero stores; DRAM needs counters")


def advection_family_source(source, members, *, zero_tendency=True, audit_options=None):
    """Dispatch four unchanged advection float bodies in one family launch.

    Each x-block region owns one staggering. Its device body receives scalar
    virtual coordinates, and its original bounds guard excludes excess y/z
    blocks. No output from one staggering is consumed by another staggering.
    N=1 returns the original translation unit and has no new family entry.
    """
    from woof.ensemble.batch_kernel import (
        _entry_parts, _members, PointerSpec, _active_source, _effective_options)
    from woof.ensemble.batch_operators import _FLUX_SPECS
    members = _members(members)
    if members == 1:
        return source, None
    candidates = tuple(flux_trial_source(source, spec, members, zero_tendency=zero_tendency)
                       for spec in _FLUX_SPECS.values())
    last_spec = _FLUX_SPECS["z"]
    context = _effective_options(last_spec.options) if audit_options is None else tuple(audit_options)
    prefix_end = _entry_parts(candidates[-1], last_spec, context)[0]
    before_entry = candidates[-1][:prefix_end]
    linkage = re.search(r'extern\s+"C"\s*$', before_entry)
    if linkage is None:
        raise BatchKernelUnsupported("audited stencil entry lost C linkage before family extraction")
    prefix = before_entry[:linkage.start()]
    if re.search(r"\b(?:blockIdx|gridDim|threadIdx|blockDim|__shared__|__syncthreads|"
                 r"__syncwarp|atomic\w*|__shfl\w*)\b",
                 _masked(_active_source(prefix, context))):
        raise BatchKernelUnsupported(
            "family field helpers use implicit grid/thread coordinates or shared collectives; "
            "dispatch would give them another staggering's coordinates or member group")
    functions = []
    for candidate, spec in zip(candidates, _FLUX_SPECS.values()):
        _, start, end, body_start, body_end, _, _, _ = _entry_parts(candidate, spec, context)
        body = candidate[body_start + 1:body_end]
        masked = _masked(body)
        replacements = []
        for match in re.finditer(r"\bblockIdx\s*\.\s*([xyz])\b", masked):
            replacements.append((match.start(), match.end(), "__trial_block_" + match[1]))
        for lo, hi, replacement in reversed(replacements):
            body = body[:lo] + replacement + body[hi:]
        if re.search(r"\b(?:blockIdx|gridDim|__shared__|__syncthreads|__syncwarp|atomic\w*|__shfl\w*)\b", _masked(body)):
            raise BatchKernelUnsupported(
                f"{spec.entry}: family dispatch cannot preserve an implicit grid coordinate or collective")
        functions.append("__device__ __forceinline__ void __trial_" + spec.entry + "("
                         + candidate[start + 1:end]
                         + ", unsigned int __trial_block_x, unsigned int __trial_block_y, "
                         "unsigned int __trial_block_z) {\n" + body + "}\n")
    fields = ("theta", "u", "v", "w", "ru", "rv", "rw", "theta_t", "u_t", "v_t", "w_t")
    shared = ("rdnw", "rdn", "fnm", "fnp", "msft", "msfu", "msfv")
    pointers = tuple(PointerSpec(name, "member") for name in fields)
    pointers += tuple(PointerSpec(name, "shared") for name in shared)
    outputs = frozenset(("theta_t", "u_t", "v_t", "w_t"))
    parameters = [f"{'real' if name in outputs else 'const real'}* __restrict__ {name}"
                  for name in fields + shared]
    # The entries' trailing vorder: scalars and w take WRF's
    # v_sca_adv_order (advect_w keys its vertical order on the scalar
    # order), u and v take v_mom_adv_order.
    parameters += ["real dx_inv", "real dy_inv", "int nz", "int ny", "int nx",
                   "int open_x", "int open_y", "int has_msf", "int boundary_spec",
                   "int vorder_scalar", "int vorder_momentum"]
    common = "dx_inv, dy_inv, nz, ny, nx, open_x, open_y, has_msf, boundary_spec, "
    coordinates = ", __trial_family_x, blockIdx.y, blockIdx.z"
    calls = (
        "__trial_flux_div_scalar(theta, ru, rv, rw, theta_t, rdnw, fnm, fnp, msft, "
        + common + "vorder_scalar" + coordinates,
        "__trial_flux_div_u(u, ru, rv, rw, u_t, rdnw, fnm, fnp, msfu, "
        + common + "vorder_momentum" + coordinates,
        "__trial_flux_div_v(v, ru, rv, rw, v_t, rdnw, fnm, fnp, msfv, "
        + common + "vorder_momentum" + coordinates,
        "__trial_flux_div_w(w, ru, rv, rw, w_t, rdn, fnm, fnp, msft, "
        + common + "vorder_scalar" + coordinates,
    )
    dispatch = (
        "extern \"C\" __global__ void flux_div_family(" + ", ".join(parameters) + ") {\n"
        f"const unsigned int __trial_scalar_blocks = "
        f"(static_cast<unsigned long long>(nx) + {_TPB - 1}u) / {_TPB}u;\n"
        f"const unsigned int __trial_u_blocks = "
        f"(static_cast<unsigned long long>(nx) + 1u + {_TPB - 1}u) / {_TPB}u;\n"
        "unsigned int __trial_family_x = blockIdx.x;\n"
        "if (__trial_family_x < __trial_scalar_blocks) {\n" + calls[0] + "); return; }\n"
        "__trial_family_x -= __trial_scalar_blocks;\n"
        "if (__trial_family_x < __trial_u_blocks) {\n" + calls[1] + "); return; }\n"
        "__trial_family_x -= __trial_u_blocks;\n"
        "if (__trial_family_x < __trial_scalar_blocks) {\n" + calls[2] + "); return; }\n"
        "__trial_family_x -= __trial_scalar_blocks;\n"
        "if (__trial_family_x < __trial_scalar_blocks) {\n" + calls[3] + "); }\n}\n")
    spec = KernelSpec("ensemble_layout_trials", "flux_div_family", pointers)
    return prefix + "\n".join(functions) + dispatch, spec


def prepare_advection_family_trial(rows, ru, rv, rw, fnm, fnp, *, dx, dy,
                                    open_x=False, open_y=False, has_msf=False,
                                    specified=False, zero_tendency=True,
                                    vorder_scalar=3, vorder_momentum=3,
                                    horder_scalar=5, horder_momentum=5, theta_offset=False):
    """Bind the four-stagger family with disjoint output and shared-field audits.

    ``vorder_scalar`` (WRF v_sca_adv_order) reaches the scalar and w rows,
    ``vorder_momentum`` (v_mom_adv_order) the u and v rows."""
    from woof.ensemble import batch_operators as operators
    from woof.ensemble.batch_fluxes import _cuda_array, _separate, _scalar_index_limit
    rows = tuple(rows)
    if len(rows) != 4 or tuple(row[-1] for row in rows) != ("", "x", "y", "z"):
        raise ValueError("family dispatch needs scalar/u/v/w rows in original order")
    arrays = tuple(row[0] for row in rows) + (ru, rv, rw) + tuple(row[1] for row in rows)
    for index, array in enumerate(arrays):
        _cuda_array(array, f"family field {index}", 4)
    members, nz, ny, nx = map(int, rows[0][0].shape)
    shapes = ((members, nz, ny, nx), (members, nz, ny, nx + 1),
              (members, nz, ny + 1, nx), (members, nz + 1, ny, nx))
    def check(array, expected, name):
        if tuple(array.shape) != expected:
            raise ValueError(f"{name} needs complete family/C-grid shape {expected}")
    for row, expected in zip(rows, shapes):
        check(row[0], expected, "transported field")
        check(row[1], expected, "tendency")
        operators._shared_profile(row[2], "spacing", nz)
        operators._cuda_float32(row[3], "map factor")
        if tuple(row[3].shape) != expected[2:]:
            raise ValueError("family map factor needs its target staggering")
    for value, expected, name in ((ru, shapes[1], "ru"), (rv, shapes[2], "rv"), (rw, shapes[3], "rw")):
        check(value, expected, name)
    for name, value in (("fnm", fnm), ("fnp", fnp)):
        operators._shared_profile(value, name, nz)
    if any(row[2].data.ptr != rows[0][2].data.ptr for row in rows[1:3]):
        raise ValueError("family scalar/u/v spacing must be one verified shared allocation")
    if rows[3][3].data.ptr != rows[0][3].data.ptr:
        raise ValueError("family scalar/w map factors must be one verified shared allocation")
    inputs = tuple((f"field {at}", row[0]) for at, row in enumerate(rows))
    inputs += (("ru", ru), ("rv", rv), ("rw", rw), ("fnm", fnm), ("fnp", fnp))
    inputs += tuple((f"spacing/map {at}/{part}", row[part]) for at, row in enumerate(rows) for part in (2, 3))
    for at, row in enumerate(rows):
        _separate(row[1], inputs + tuple((f"tendency {other}", value[1])
                                        for other, value in enumerate(rows) if other != at))
    if (open_x and nx < operators.FIFTH_ORDER_STENCIL_AXIS
            or open_y and ny < operators.FIFTH_ORDER_STENCIL_AXIS):
        raise ValueError("open family advection needs axis >= 7 so boundary degrade bands do not overlap")
    _scalar_index_limit(max(array.size // members for array in arrays))
    dx, dy = operators._finite(dx, "dx"), operators._finite(dy, "dy")
    if dx <= 0 or dy <= 0:
        raise ValueError("family advection spacing must be positive")
    if vorder_scalar not in (3, 5) or vorder_momentum not in (3, 5):
        raise ValueError("family advection vorder must be 3 or 5 (the WRF vert_order "
                         "ladders the kernel carries)")
    row_orders = {"": vorder_scalar, "x": vorder_momentum, "y": vorder_momentum,
                  "z": vorder_scalar}
    row_horders = {"": horder_scalar, "x": horder_momentum, "y": horder_momentum,
                   "z": horder_scalar}
    family_defines = operators.advection_order_defines(horder_scalar)
    if members > 1 and (operators.advection_order_defines(horder_momentum) != family_defines
                        or theta_offset):
        raise BatchKernelUnsupported(
            "the family translation unit compiles one horizontal order tier for all four "
            f"rows; scalar order {horder_scalar}, momentum order {horder_momentum}"
            f"{' and the theta offset row' if theta_offset else ''} need per-row entries "
            "(family=False), or the family would advect a row at another order than a single run")
    if members == 1:
        originals = tuple(prepare_flux_div_trial(
            row[0], ru, rv, rw, row[1], row[2], fnm, fnp, row[3], dx=dx, dy=dy,
            stagger=row[4], open_x=open_x, open_y=open_y, has_msf=has_msf,
            spec=specified, zero_tendency=False,
            vorder=row_orders[row[4]], horder=row_horders[row[4]],
            theta_offset=theta_offset and row[4] == "") for row in rows)
        scalar_zero = None
        if zero_tendency:
            from woof.ensemble.batch_bookkeeping import prepare_bookkeeping
            scalar_zero = prepare_bookkeeping(tuple((row[1], row[1]) for row in rows), members=1, zero=True)
        def scalar_family():
            if scalar_zero is not None:
                scalar_zero()
            for original in originals:
                original()
        return _trial(scalar_family, candidate="advection_family", members=1,
                      n1_original_entries=True, family_kernel_launches_per_stage=0,
                      delegated_original_entries_per_stage=4,
                      delegated_zero_kernel_calls_per_stage=int(bool(zero_tendency)),
                      zero_tendency=bool(zero_tendency))
    from woof.ensemble.batch_kernel import _runtime_audit_options
    from woof.core.kernel_shape import shape_defines, specialize_source
    scalar_source = specialize_source("advection", _order_source(family_defines),
        shape_defines("advection", "flux_div_scalar", (nz, ny, nx)))
    source, spec = advection_family_source(
        scalar_source, members, zero_tendency=zero_tendency,
        audit_options=_runtime_audit_options(operators.FLUX_DIV_SCALAR_SPEC))
    values = arrays + (rows[0][2], rows[3][2], fnm, fnp,
                       rows[0][3], rows[1][3], rows[2][3])
    args = values + (operators._kernel_scalar(1.0 / dx, "inverse dx"),
                     operators._kernel_scalar(1.0 / dy, "inverse dy"),
                     np.int32(nz), np.int32(ny), np.int32(nx), np.int32(open_x),
                     np.int32(open_y), np.int32(has_msf), np.int32(specified),
                     np.int32(vorder_scalar), np.int32(vorder_momentum))
    scalar_blocks = (nx + _TPB - 1) // _TPB
    u_blocks = (nx + 1 + _TPB - 1) // _TPB
    grid = (3 * scalar_blocks + u_blocks, ny + 1, nz + 1)
    strides = {pointer.name: (0 if pointer.role == "shared" else value.strides[0])
               for pointer, value in zip(spec.pointers, values)}
    launch = prepare_batch_source_launch(
        source, spec, members, grid, (_TPB, 1, 1), args, pointer_strides=strides)
    return _trial(launch, candidate="advection_family_dispatch", members=members,
                  n1_original_entries=False, family_kernel_launches_per_stage=1,
                  original_entry_bodies_per_stage=4, zero_tendency=bool(zero_tendency),
                  source_sha256=sha256(source.encode()).hexdigest(),
                  kernel_attributes=_resources(source, spec, members, launch),
                  byte_limit="family dispatch removes launches; zero fusion retains its separate address-byte bound")


def _order_source(defines):
    """The advection unit at the scalar launcher's horizontal order tier."""
    from woof.core.kernels import module_source, module_source_int_defines
    return (module_source_int_defines("advection", defines) if defines
            else module_source("advection"))


def prepare_stage_trials(state, ru, rv, ww, rows, *, family=False,
                         horders=None, theta_offset=False):
    """Bind a complete stage trial: Omega and the four advection rows with their RK zero."""
    cfg = state.cfg
    rows = tuple(rows)
    if len(rows) != 4 or tuple(row[-1] for row in rows) != ("", "x", "y", "z"):
        raise ValueError("stage trial needs the scalar/u/v/w advection family in original order")
    options = dict(dx=cfg.dx, dy=cfg.dy, has_msf=state.has_msf)
    from woof.core.advection import vertical_orders
    vorder_scalar, vorder_momentum = vertical_orders(cfg)
    if horders is None:
        from woof.ensemble.batch_operators import flux_row_horizontal_orders
        horders = flux_row_horizontal_orders(cfg)
    row_orders = {"": vorder_scalar, "x": vorder_momentum, "y": vorder_momentum,
                  "z": vorder_scalar}
    omega = prepare_omega_trial(ru, rv, ww, state.dnw, state.c1h, msft=state.msft, **options)
    if family:
        advection = (prepare_advection_family_trial(
            rows, ru, rv, ww, state.fnm, state.fnp, zero_tendency=True,
            vorder_scalar=vorder_scalar, vorder_momentum=vorder_momentum,
            horder_scalar=horders[""], horder_momentum=horders["x"],
            theta_offset=theta_offset, **options),)
    else:
        advection = tuple(prepare_flux_div_trial(
            field, ru, rv, ww, tendency, spacing, state.fnm, state.fnp, msf,
            stagger=stagger, zero_tendency=True, vorder=row_orders[stagger],
            horder=horders[stagger], theta_offset=theta_offset and stagger == "", **options)
            for field, tendency, spacing, msf, stagger in rows)
    metadata = {"selection": "outermost", "fused_zero_fields": ("rth_t", "ru_t", "rv_t", "rw_t"),
                "advection_family_dispatch": bool(family), "omega": dict(omega.metadata),
                "advection": tuple(dict(launch.metadata) for launch in advection)}
    return omega, advection, metadata

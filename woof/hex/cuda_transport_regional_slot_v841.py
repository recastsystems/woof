"""Regional scalar transport using the acoustic stencil's slot-major tables."""

from .cuda_fp32 import CUDA_FTZ_HELPERS
from .cuda_regional_v841 import CUDA_REGIONAL_SOURCE
from .cuda_transport import _CUDA_SOURCE as CUDA_TRANSPORT_SOURCE
from .regional_v841 import N_RELAX_ZONE


_MODULE_KEY = "hexcore.cuda_transport_regional_slot_v841"
_THREADS = 128
_FLUX_NAME = "transport_fluxes_regional_hoist_v841"
_REGIONAL_ZONE = f"#define REGIONAL_N_RELAX_ZONE {int(N_RELAX_ZONE)}"


def _entrypoint(source: str, name: str) -> str:
    start = source.index(f'extern "C" __global__ void {name}(')
    end = source.index("\n}\n", start) + 3
    return source[start:end]


def _definition(source: str, prefix: str) -> str:
    return next(line for line in source.splitlines() if line.startswith(prefix))


def _slot_major_transport_finish_source() -> str:
    """Compile the hoisted finish with the existing slot-major cell tables."""
    name = "transport_standard_finish_regional_hoist_v841"
    source = CUDA_REGIONAL_SOURCE
    kernel = _entrypoint(source, name).replace(name, "transport_standard_finish_regional_slot_v841")
    cell_major_index = "RCES(cell, slot, max_edges)"
    if kernel.count(cell_major_index) != 4:
        raise ValueError(f"{name} has unexpected mesh table access")
    kernel = kernel.replace(cell_major_index, "((slot) * ncells + cell)")
    macros = ("RC2(", "RE2(", "RQ3(", "RQE3(", "RQI3(", "REG_HOIST_CELL ")
    definitions = [
        _definition(source, f"#define {macro}")
        for macro in macros
    ]
    return "\n".join((CUDA_FTZ_HELPERS, _REGIONAL_ZONE, *definitions, kernel))


_SLOT_MAJOR_FINISH_SOURCE = _slot_major_transport_finish_source()


def _flux_body(source: str, name: str) -> str:
    """Take a stock stencil, with the calling block supplying its index."""
    kernel = _entrypoint(source, name)
    element = "    const int element = blockDim.x * blockIdx.x + threadIdx.x;\n"
    if kernel.count(element) != 1:
        raise ValueError(f"{name} has unexpected thread indexing")
    return (
        kernel.replace('extern "C" __global__ void', "__device__ __forceinline__ void")
        .replace(f"{name}(", f"{name}(const int element,")
        .replace(element, "")
    )


_FUSED_FLUX_SOURCE = "\n".join((
    CUDA_FTZ_HELPERS,
    _REGIONAL_ZONE,
    *(_definition(CUDA_REGIONAL_SOURCE, f"#define {name}")
      for name in ("RE2(", "RQ3(", "RQE3(", "RADV(", "REG_HOIST_ADV ")),
    *(_definition(CUDA_TRANSPORT_SOURCE, f"#define {name}") for name in ("C2(", "Q3(", "QI3(")),
    _definition(CUDA_TRANSPORT_SOURCE, "__constant__ float mpas_third_order_denominator"),
    _flux_body(CUDA_REGIONAL_SOURCE, "transport_edge_values_regional_hoist_v841"),
    _flux_body(CUDA_TRANSPORT_SOURCE, "transport_vertical_flux_hoist"),
    r"""
extern "C" __global__ void transport_fluxes_regional_hoist_v841(
    const int ntracers, const int nlev, const int ncells, const int nedges,
    const int width, const float coefficient, const int *bdy_mask_edge,
    const float *dv_edge, const int *cells_on_edge, const float *stage,
    const float *velocity, const float *adv, const float *adv3,
    const int *n_adv, const int *adv_cells, float *edge_values, const int lpt,
    const int edge_blocks, const float *vertical_velocity, const float *fzm,
    const float *fzp, float *vertical_flux)
{
    const int block = blockIdx.x;
    if (block < edge_blocks) {
        const int element = block * blockDim.x + threadIdx.x;
        transport_edge_values_regional_hoist_v841(
            element, ntracers, nlev, ncells, nedges, width, coefficient,
            bdy_mask_edge, dv_edge, cells_on_edge, stage, velocity,
            adv, adv3, n_adv, adv_cells, edge_values, lpt);
    } else {
        const int element = (block - edge_blocks) * blockDim.x + threadIdx.x;
        transport_vertical_flux_hoist(
            element, ntracers, nlev, ncells, coefficient, stage, vertical_velocity,
            fzm, fzp, vertical_flux);
    }
}
""",
))


def launch_fused_transport_fluxes(kernels, edge_count, interface_count, edge_args, vertical_args):
    """Launch horizontal and vertical fluxes on disjoint CUDA blocks."""
    import numpy as np

    edge_blocks = (edge_count + _THREADS - 1) // _THREADS
    interface_blocks = (interface_count + _THREADS - 1) // _THREADS
    kernel = kernels.cache.raw_kernel(
        _FLUX_NAME, _FUSED_FLUX_SOURCE,
        module_key=f"{_MODULE_KEY}.fluxes",
    )
    kernel((edge_blocks + interface_blocks,), (_THREADS,),
           (*edge_args, np.int32(edge_blocks), *vertical_args))


def launch_slot_major_transport_finish(kernels, count, args):
    if count < 1:
        return
    kernel = kernels.cache.raw_kernel(
        "transport_standard_finish_regional_slot_v841", _SLOT_MAJOR_FINISH_SOURCE,
        module_key=_MODULE_KEY,
    )
    kernel(((count + _THREADS - 1) // _THREADS,), (_THREADS,), args)

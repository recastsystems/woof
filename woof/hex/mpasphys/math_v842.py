"""Shared GNU elementary math for MPAS carriers, with no private transcription."""
from functools import lru_cache
from importlib.resources import files
import re


# Pure in its argument and the installed woof headers. Breakage it prevents: U-MPASPHYS-1, the
# per-step carrier launches re-read three header files from disk and re-ran this regex every call.
@lru_cache(maxsize=64)
def _bind_glibc_math(source):
    """Bind native glibc-exact math; mpas_vector_reconstruction.F:303-323; mpas_atmphys_interface.F:504-519."""
    root = files('woof.core.kernels')
    headers = '\n'.join(root.joinpath(name).read_text() for name in (
        'glibc_flt32.cuh', 'flt32_expf_fma.cuh', 'glibc_trig_flt32.cuh'))
    names = dict(sinf='glibc_sinf', cosf='glibc_cosf',
                 logf='gfk_log', expf='gfk_exp_fma')
    source = re.sub(r'\b(sinf|cosf|logf|expf)\s*(?=\()',
                    lambda match: names[match.group(1)], source)
    return headers + '\n' + source


def bind_common_carrier_math(source):
    """Bind native math: glibc's binary32 sinf/cosf/logf/expf, the words the host libm gives (their kernels hold
    binary64 steps). With the experimental ``WOOF_HEX_FAST_NATIVE_MATH`` (on under ``GPUWM_FWD_SPEED=1``, refused
    under strict numerics) the carrier keeps CUDA's own binary32 functions instead: no binary64 instructions on
    cards whose binary64 rate is 1/64 of binary32; the values move in their last bits."""
    from ..turbo_controls import fast_native_math_enabled
    if fast_native_math_enabled():
        return source
    return _bind_glibc_math(source)

"""The constants a plain WSM6 runs with are the exact form's (GPU tier). See test_wsm6_gamma_constants.py."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

from test_wsm6_gamma_constants import KERNEL  # noqa: E402

from woof.hex import numerics, rkind_libm  # noqa: E402
from woof.hex.mpasphys import wsm6_v842 as w  # noqa: E402
from woof.hex.mpasphys.binary32_source import default_text  # noqa: E402

#: constant: its argument (mp_wsm6.F90:113-151)
GAMMAS = {"g1pbr": "bvtr1", "g3pbr": "bvtr3", "g4pbr": "bvtr4", "g6pbr": "bvtr6", "g5pbro2": "bvtr2",
          "g1pbs": "bvts1", "g3pbs": "bvts3", "g4pbs": "bvts4", "g5pbso2": "bvts2",
          "g1pbg": "bvtg1", "g3pbg": "bvtg3", "g4pbg": "bvtg4", "g5pbgo2": "bvtg2"}


def test_the_thirteen_gamma_constants_are_the_exact_forms(monkeypatch):
    header = rkind_libm.wsm6_device_math_header()
    constants = np.zeros(26, np.float32)
    constants[[2, 15, 16, 17]] = 1846.4, 1.28, 1000.0, 4190.0      # cpv, air density, water density, liquid heat capacity
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    w._state_kernel_on.cache_clear()
    raw = w.initialized_state_bytes(cp.asarray(constants), hail_opt=0, device_math_header=header)
    w._state_kernel_on.cache_clear()
    exact = {name: cp.asnumpy(raw[name]).view(np.float32)[0] for name in (*GAMMAS, *GAMMAS.values())}
    # The function in the text a run compiles, after the step that swaps the shared software functions for the card's.
    source = default_text(w.cuda_source(header, max_levels=2, numerics="fast"), "fast")
    source = source[:source.index('extern "C" __global__')] + KERNEL
    from cupy.cuda import compiler
    image, _ = compiler.compile_using_nvrtc(source, options=w.compiler_options("fast"), arch=cp.cuda.Device().compute_capability)
    module = cp.cuda.function.Module()
    module.load(image)
    out = cp.zeros(1, cp.float32)
    for name, argument in GAMMAS.items():
        module.get_function("gamma_of")((1,), (1,), (cp.asarray(exact[argument], cp.float32).reshape(1), out))
        assert float(out[0]) == exact[name] > 0.5, (name, exact[name], float(out[0]))

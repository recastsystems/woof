"""The fused RRTMG shortwave branch is taken only by an instance whose kernels come from CudaSW's own _k.

THE BREAKAGE (3.0.13 cut, 8 Dec 2026): with GPUWM_RRTMG_FAST a fast-numerics default, a subclass serving its own
module through its own _k (published woof hex 0.7.5's MPAS RRTMG shortwave) was asked for rsw_spcvmc_fused_b, which
its module does not carry: CUDA_ERROR_NOT_FOUND at the first shortwave call of every hrrrv5 forecast."""
from __future__ import annotations

import inspect

from woof.core import rrtmg_sw


def test_the_engine_instance_takes_the_fused_branch():
    engine = object.__new__(rrtmg_sw.CudaSW)
    assert engine._fused_sw_ok() is True


def test_a_subclass_serving_its_own_kernels_keeps_the_ordinary_pair():
    class OwnModule(rrtmg_sw.CudaSW):
        def _k(self, name):
            raise AssertionError(f"its own module, asked for {name}")

    assert object.__new__(OwnModule)._fused_sw_ok() is False


def test_a_subclass_that_keeps_the_engine_k_still_fuses():
    class Plain(rrtmg_sw.CudaSW):
        pass

    assert object.__new__(Plain)._fused_sw_ok() is True


def test_the_fused_branch_asks_the_instance_first():
    source = inspect.getsource(rrtmg_sw.CudaSW.rrtmg_sw_batched_device)
    assert "rrtmg_fast.enabled() and self._fused_sw_ok() and rrtmg_fast.sw_fused_fits(nlayers)" in source

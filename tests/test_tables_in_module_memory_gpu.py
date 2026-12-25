"""A table uploaded into a module's own constant memory survives the battery's change of numerics mode."""
import numpy as np
import pytest


@pytest.mark.gpu
def test_a_dropped_module_comes_back_with_its_table():
    import cupy as cp

    from conftest import drop_kernel_handles
    from woof.core import uwpbl

    def table():
        return cp.asnumpy(cp.ndarray((len(uwpbl.ESTBL),), dtype=cp.float64, memptr=uwpbl._module().get_global("UW_ESTBL")))

    np.testing.assert_array_equal(table(), uwpbl.ESTBL)
    drop_kernel_handles()
    np.testing.assert_array_equal(table(), uwpbl.ESTBL)

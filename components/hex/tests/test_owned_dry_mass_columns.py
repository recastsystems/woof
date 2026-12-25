"""The dry-air mass diagnostic: the per-column kernel equals the whole-array reduction to rounding."""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - CPU tier
    pytest.skip("no CUDA device", allow_module_level=True)

from woof.hex.drivers import run_cuda_v841_forecast as fc


@pytest.mark.parametrize("cells,levels,solve", [(163842, 55, None), (1000, 7, 900)])
def test_columns_match_reduction(cells, levels, solve):
    rng = np.random.default_rng(3)
    rho = cp.asarray(rng.uniform(0.01, 1.3, (levels, cells)).astype(np.float32))
    area = rng.uniform(1e9, 4e9, cells)
    rdzw = rng.uniform(1e-4, 1e-2, levels + 1).astype(np.float32)
    atm = SimpleNamespace(mesh=SimpleNamespace(area_cell=area), vertical=SimpleNamespace(rdzw=rdzw))
    value, note = fc._owned_dry_mass(atm, SimpleNamespace(rho=rho), lambda a: solve, cp)
    assert note is None
    n = cells if solve is None else solve
    ref = float((rho[:, :n].astype(cp.float64) * cp.asarray(area)[None, :n]
                 / cp.asarray(rdzw)[:levels, None].astype(cp.float64)).sum())
    assert value == pytest.approx(ref, rel=1e-12)


def test_non_contiguous_takes_the_old_reduction():
    rho = cp.ones((5, 20), dtype=cp.float32)[:, ::2]
    atm = SimpleNamespace(mesh=SimpleNamespace(area_cell=np.full(10, 2.0)),
                          vertical=SimpleNamespace(rdzw=np.full(5, 0.5, dtype=np.float32)))
    value, note = fc._owned_dry_mass(atm, SimpleNamespace(rho=rho), lambda a: None, cp)
    assert note is None and value == pytest.approx(5 * 10 * 4.0)


def test_the_late_check_holds_its_own_steps_mass():
    """The next step's graph writes over the density before the check reads the sum."""
    rho = cp.full((7, 1001), 1.0, dtype=cp.float32)
    atm = SimpleNamespace(mesh=SimpleNamespace(area_cell=np.full(1001, 2.0)),
                          vertical=SimpleNamespace(rdzw=np.full(8, 0.5, dtype=np.float32)), state=SimpleNamespace(rho=rho))
    read = fc.start_step_dry_mass({"driver": SimpleNamespace(atmosphere=atm), "solve_cells": 1000}, cp)
    rho.fill(3.0)
    assert read() == (7 * 1000 * 4.0, None)


def test_a_sum_that_is_no_number_is_a_note():
    """The forecast receipt refuses NaN, and a run that ends without a receipt is started again with half the step."""
    rho = cp.full((7, 10), cp.nan, dtype=cp.float32)
    atm = SimpleNamespace(mesh=SimpleNamespace(area_cell=np.full(10, 2.0)),
                          vertical=SimpleNamespace(rdzw=np.full(8, 0.5, dtype=np.float32)))
    assert fc._owned_dry_mass(atm, SimpleNamespace(rho=rho), lambda a: None, cp) == (None, "the sum is nan")

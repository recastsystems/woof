"""BC ageing's OC co-product never leaves OC2 below zero.

A 12 km run with smoke, GOCART carbon and EDGAR stopped at hour 2 at the
health gate on oc2 = -3.7e-23 ug/kg, left there by aging.gocart: WRF's
oc2 += 8*dBC2 (module_gocart_aerosols.F:70) has no floor, and in a cell with
hydrophilic BC but no hydrophobic BC, BC1's floored loss makes dBC2 negative.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


def _cells():
    """One column of floor-adjacent cells: no BC1, no OC, a trace of BC2."""
    nz, ny, nx = 4, 1, 3
    values = {"bc1": 0.0, "bc2": 1.0e-20, "oc1": 0.0, "oc2": 0.0}
    return {k: np.full((nz, ny, nx), v, np.float32) for k, v in values.items()}


def test_the_coproduct_target_is_oc2():
    from woof.chem_table import chem_names, load_sets
    from woof.core.chem_ageing import coproduct_targets, participants

    ordered, dicts = participants(load_sets(chem_names("gocart_simple"), ()))
    assert [ordered[i].name for i in coproduct_targets(dicts)] == ["oc2"]


@requires_gpu
@pytest.mark.gpu
def test_the_kernel_alone_takes_oc2_below_zero_and_the_step_does_not():
    import cupy as cp

    from woof.chem_table import chem_names, load_sets
    from woof.core.chem_ageing import (launch_ageing, pack_parameters,
                                        participants, step, upload_parameters)

    table = load_sets(chem_names("gocart_simple"), ())
    ordered, dicts = participants(table)
    cells = _cells()

    bare = [cp.asarray(cells[r.name]) for r in ordered]
    launch_ageing(bare, upload_parameters(pack_parameters(dicts)), 60.0)
    oc2 = [r.name for r in ordered].index("oc2")
    # WRF's own arithmetic: the case the run stopped on.
    assert float(bare[oc2][:-1].min()) < 0.0

    state = SimpleNamespace(chem=SimpleNamespace())
    for r in ordered:
        setattr(state, r.state_attr, cp.asarray(cells[r.name]))
    ctx = SimpleNamespace(cfg=SimpleNamespace(chemdt=0.0, dt=60.0), state=state,
                          table=table, field=lambda row: getattr(state, row.state_attr))
    step(ctx, 60.0, 1)
    fields = {r.name: getattr(state, r.state_attr).get() for r in ordered}
    assert fields["oc2"].min() >= 0.0
    # Only the negative values moved: every other row is the kernel's.
    for r, b in zip(ordered, bare):
        if r.name != "oc2":
            np.testing.assert_array_equal(fields[r.name], b.get())
    np.testing.assert_array_equal(fields["oc2"], np.maximum(bare[oc2].get(), 0))

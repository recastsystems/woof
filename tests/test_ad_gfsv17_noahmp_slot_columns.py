# SPDX-License-Identifier: Apache-2.0
"""The Noah-MP slot twin writes back only the columns the forward driver runs (on a card; no kernel is built).

THE BREAKAGE THIS PREVENTS: noahmpdrv_run works on a column only when it is flagged for the surface pass and has land.
On the second surface pass no column (or only the calm ones) runs, and the forward keeps the fluxes of the first.  The
slot twin wrote the kernel output tangent over the whole array and zeroed the whole output adjoint, so the second
pass erased the derivative of every pure output of the first: the whole gfs_v17 step carried no land heat flux,
surface humidity, albedo or runoff sensitivity, while each pass alone and every dot test read right.
"""
from __future__ import annotations

import numpy as np
import pytest


def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


class _Pool(dict):
    def __call__(self, name):
        return self[name]


def _slot(cp, ran):
    from woof.ad.gfsv17.noahmp_slots import NoahmpDrv
    specs = NoahmpDrv._ARR_SPECS
    n = len(ran)

    class Kernel:
        """A stand-in for the generated kernel twin with the shape of the driver: nothing depends on anything, an
        inout argument passes through, a pure output has no tangent and gives its inputs no adjoint."""

        def tangent(self, values, tangents, scalars, ncol):
            return {}, {k: (tangents[k].copy() if k in tangents else cp.zeros_like(values[k]))
                        for k, _, ct, _, _ in specs if ct == "real_t"}

        def adjoint(self, values, seeds, scalars, ncol):
            return {}, {k: (seeds[k].copy() if it == "inout" else cp.zeros_like(values[k]))
                        for k, _, ct, it, _ in specs if ct == "real_t" and it in ("in", "inout")}, {}

    class Slot(NoahmpDrv):
        def _get_twin(self):
            return Kernel()

        def _pack_values(self, f):
            values = {}
            for k, _, ct, _, _ in specs:
                if ct == "bool":
                    values[k] = cp.asarray(np.asarray(ran) if k == "flag_iter" else np.ones(n, bool))
                else:
                    values[k] = cp.zeros(n, np.int32 if ct == "int" else np.float64)
            return values, {}, n

    return Slot(), specs


def _names(specs, intent):
    from woof.ad.gfsv17.noahmp_slots import _NOAHMP_PASSIVE
    seen = [std for k, std, ct, it, _ in specs if ct == "real_t" and k not in _NOAHMP_PASSIVE]
    return [std for k, std, ct, it, _ in specs
            if ct == "real_t" and it == intent and k not in _NOAHMP_PASSIVE and seen.count(std) == 1]


def test_a_pure_output_keeps_its_tangent_and_adjoint_on_columns_the_forward_does_not_run():
    cp = _cupy()
    ran = [True, False, True, False]
    slot, specs = _slot(cp, ran)
    out = _names(specs, "out")[0]
    d = _Pool({out: cp.ones(4)})
    slot.tl({}, d)
    assert cp.asnumpy(d[out]).tolist() == [0.0, 1.0, 0.0, 1.0]      # written where the driver ran, kept elsewhere
    a = _Pool({out: cp.ones(4)})
    slot.ad({}, a)
    assert cp.asnumpy(a[out]).tolist() == [0.0, 1.0, 0.0, 1.0]


def test_a_pass_that_runs_no_column_is_the_identity_on_the_whole_derivative_pool():
    cp = _cupy()
    slot, specs = _slot(cp, [False] * 5)
    names = _names(specs, "out")[:3] + _names(specs, "inout")[:3]
    rng = np.random.default_rng(3)
    for sweep in (slot.tl, slot.ad):
        pool = _Pool({k: cp.asarray(rng.standard_normal(5)) for k in names})
        before = {k: cp.asnumpy(v).copy() for k, v in pool.items()}
        sweep({}, pool)
        for k in names:
            assert np.array_equal(cp.asnumpy(pool[k]), before[k]), k


def test_an_inout_argument_passes_through_once_on_every_column():
    cp = _cupy()
    slot, specs = _slot(cp, [True, False, True, False])
    io = _names(specs, "inout")[0]
    for sweep in (slot.tl, slot.ad):
        pool = _Pool({io: cp.asarray([1.0, 2.0, 3.0, 4.0])})
        sweep({}, pool)
        assert cp.asnumpy(pool[io]).tolist() == [1.0, 2.0, 3.0, 4.0]

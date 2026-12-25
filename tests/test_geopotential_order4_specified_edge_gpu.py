"""Fourth-order geopotential advection beside a specified x edge.

With h_sca_adv_order = 3 or 4, rhs_ph's x loop has no specified guard
(module_big_step_utilities_em.F, "ELSE IF (advective_order <= 4)"), so at the
first column inside the edge it reads two columns west, one column outside the
domain, where set_physical_bc3d has put the edge column.  The kernel read the
column at the far side of the domain instead: the height difference between the
two edges, terrain included, was advected into the first column at the wind
speed.  The same loop is followed by the second-order edge pickup, so WRF
advects that column twice.

The default advects it once, with the pickup, as WRF's own y loop does.
Strict numerics keeps WRF's two terms and reads WRF's halo.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

pytest.importorskip("cupy")


def _x_term(fx, i, twice):
    """rhs_ph's x term at column ``i`` (levels 1..nz-1), binary64."""
    f = {k[6:]: np.asarray(v, np.float64) for k, v in fx.items() if k.startswith("input_")}
    nz, ny, nx = f["T"].shape
    k = np.arange(1, nz)
    phi, mut, u = f["PH"] + f["PHB"], f["MU"] + f["MUB"], f["U"]
    c1, c2 = f["C1F"][k, None], f["C2F"][k, None]
    at = lambda p: phi[k][:, :, min(max(p, 0), nx - 1)]

    def flux(p):
        return ((c1 * 0.5 * (mut[:, p] + mut[:, p - 1]) + c2)
                * (u[k][:, :, p] + u[k - 1][:, :, p]) * f["MAPFAC_U"][:, p])
    west, east = flux(i), flux(i + 1)
    scale = 0.25 / 3000.0 / f["MAPFAC_M"][:, i]
    edge = i in (1, nx - 2)
    fourth = (west + east) / 12.0 * (8.0 * (at(i + 1) - at(i - 1)) - (at(i + 2) - at(i - 2)))
    second = east * (at(i + 1) - at(i)) + west * (at(i) - at(i - 1))
    total = (second + (fourth if twice else 0.0)) if edge else fourth
    return -scale * total


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("order", (3, 4))
@pytest.mark.parametrize("faces", (False, True))
@pytest.mark.parametrize("strict", (False, True))
def test_first_columns_inside_a_specified_x_edge(order, faces, strict, monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "strict_promised", lambda: strict)
    from woof.verify.bigstep_prep_oracle import load_prep_fixture, prep_port_outputs
    fx = dict(load_prep_fixture("real-specified5"), order=np.int32(order))
    still = dict(fx, input_U=np.zeros_like(fx["input_U"]))
    if faces:
        # the supplied-mass entry has no vertical term to share
        still, fx = (dict(f, input_V=np.zeros_like(fx["input_V"])) for f in (still, fx))
    got = (prep_port_outputs(fx, supplied_face_masses=faces)["ph_tend"].astype(np.float64)
           - prep_port_outputs(still, supplied_face_masses=faces)["ph_tend"])
    nz, ny, nx = fx["input_T"].shape
    for i in range(1, nx - 1):
        want = _x_term(fx, i, twice=strict)
        np.testing.assert_allclose(got[1:nz, :, i], want, rtol=2e-3,
                                   atol=2e-3 * np.abs(want).max(), err_msg=f"column {i}")

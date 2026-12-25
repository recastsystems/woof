"""A hydrometeor the boundary files of a region do not carry comes in as zero on the WOOF-ArWen route.

The breakage: a region started from a REFS member showed a straight strip of 35 to 40 dBZ along its west and
south-west rim, and its rain piled up there (REFS member 3, 2026-12-07 00Z, 30,120 cells at 3 km).  The boundary files
carry vapour, cloud water and rain.  Ice, snow and graupel were left to the microphysics in the specified zone, the two
outer rows: vapour was written back there every step and the snow that grew on it never was, and it flowed in.  Native
MPAS-A's boundary pool of a species the stream lacks stays at its zero allocation (mpas_atm_boundaries.F), so clear air
comes in; the WOOF-ArWen route now drives those species to zero the same way.
"""
from __future__ import annotations

import inspect

import pytest

from woof.hex.drivers import run_cuda_v841_forecast as forecast
from woof.hex.drivers.run_cuda_v841_forecast import zero_inflow_scalar_names

WSM6 = ("qv", "qc", "qr", "qi", "qs", "qg")
THOMPSON_AERO = (*WSM6, "ni", "nr", "nc", "nwfa", "nifa")
P3 = ("qv", "qc", "qr", "qi", "ni", "nr", "qir", "qib")
WET = ("lbc_qv", "lbc_qc", "lbc_qr")


@pytest.mark.parametrize("row,carried,zero", [
    (WSM6, WET, ("lbc_qi", "lbc_qs", "lbc_qg")),
    (WSM6, ("lbc_qv",), ("lbc_qc", "lbc_qr", "lbc_qi", "lbc_qs", "lbc_qg")),
    (WSM6, tuple(f"lbc_{name}" for name in WSM6), ()),
    # A number is zero with its mass; the number of a mass the file carries is unknown, not zero, and ends the list.
    (THOMPSON_AERO, WET, ("lbc_qi", "lbc_qs", "lbc_qg", "lbc_ni")),
    (THOMPSON_AERO, ("lbc_qv",), tuple(f"lbc_{name}" for name in THOMPSON_AERO[1:9])),
    # Clear air has aerosols.
    (THOMPSON_AERO, tuple(f"lbc_{name}" for name in THOMPSON_AERO[:9]), ()),
    (P3, WET, ("lbc_qi", "lbc_ni")),
    (("qv", "qc", "qr"), WET, ()),
])
def test_a_hydrometeor_the_file_lacks_comes_in_as_zero(row, carried, zero):
    added = zero_inflow_scalar_names(row, carried)
    assert added == zero
    # The boundary kernels write the leading rows of the scalar block, so the list keeps the model's own order.
    names = (*carried, *added)
    assert names == tuple(f"lbc_{name}" for name in row[:len(names)])


def test_the_host_hands_them_to_the_boundary_driver():
    source = inspect.getsource(forecast.prepare_forecast_host)
    assert "zero_inflow_scalar_names(scalar_names, driven)" in source
    assert '"driven_scalars": (*driven, *zero_inflow, *held)' in source
    assert "HENS_" not in inspect.getsource(forecast)

"""The coupled start publish under gfs_v17 never writes the ocean's SST over a start ice skin.

THE BREAKAGE THIS PREVENTS (120 km gfs_v17, 1 degree tripolar ocean, held ice, 1 h, 6 Dec 2026): in the 0 h frame the
cell at 56.3 N 163.2 E, which the init's MPAS ``xice`` calls 0.81 ice and the GFS start calls open water, had skin
temperature 277.03 K coupled against 257.39 K uncoupled (+19.6 K): the start publish (made before the GFS host is
built) chose open water from the GFS fraction alone and wrote the ocean's SST into ``tsk``, which at the start is
still the init's ice skin. By 1 h the GFS composite skin had replaced ``tsk`` in both runs. Now a cell takes the
ocean's SST at the start only where MPAS xice, the GFS fraction and slmsk all say open water.

Runs on the CPU: the start publish is driven with NumPy arrays standing in for CuPy (it uses only array calls both
share). The uncoupled path is not reached.
"""
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import ocean_coupled


@pytest.fixture
def numpy_as_cupy(monkeypatch):
    stub = types.ModuleType("cupy")
    for name in ("asarray", "where", "clip", "float32", "float64", "int32", "zeros", "any", "maximum"):
        setattr(stub, name, getattr(np, name))
    stub.asnumpy = np.asarray
    monkeypatch.setitem(sys.modules, "cupy", stub)
    return stub


def _start_publish(*, xice, fice, slmsk, tsk, sst_atm, owned, ofrac, threshold=0.02):
    """One start publish (no GFS host yet, as at the coupler's construction) on a gfs_v17 seam."""
    f = {"tsk": np.asarray(tsk, dtype=np.float32), "xice": np.asarray(xice, dtype=np.float32)}
    seam = SimpleNamespace(gfs_physics_group=True, _driver=SimpleNamespace(fields=f), _gfs_host=None)
    n = f["tsk"].size
    refreshed = []

    class _Service:
        backend = SimpleNamespace(_seam=seam)
        owned = {"sst": f["tsk"].copy(), "sstsk": f["tsk"].copy(),
                 ocean_coupled.PREFIX + "sst_atm": np.asarray(sst_atm, dtype=np.float64)}

        def convert_surface(self):
            raise AssertionError("gfs_v17 never calls the MPAS surface conversion")

        def refresh_classification(self):
            refreshed.append(True)

    o = object.__new__(ocean_coupled.CoupledOcean)
    o.service = _Service()
    o.owned = np.asarray(owned, dtype=bool)
    o.ocean_frac = np.asarray(ofrac, dtype=np.float64)
    o.threshold = threshold
    o._gfs_fice_init = None if fice is None else np.asarray(fice, dtype=np.float32)
    o._gfs_slmsk_init = None if slmsk is None else np.asarray(slmsk, dtype=np.float32)
    assert o.owned.size == n
    o.publish(convert=False)
    assert refreshed == [True]
    return f["tsk"]


def test_start_publish_keeps_ice_skin_where_mpas_xice_and_gfs_fraction_disagree(numpy_as_cupy):
    # 0: open sea, both say water           -> the ocean's SST (277.03 K)
    # 1: MPAS xice 0.81, GFS fice 0, slmsk 0 -> the start's ice skin, as uncoupled (257.39 K)   [the 6 Dec cell]
    # 2: MPAS xice 0.0, GFS fice 0.81, slmsk 2 -> the start's ice skin (254.86 K)
    # 3: MPAS xice 0.1, GFS fice 0.81, slmsk 2 -> the start's ice skin (255.50 K)
    # 4: both say ice (0.95 / 0.95, slmsk 2)  -> unchanged (250.00 K)
    # 5: half-sea coast, both say water       -> blended by ocean fraction
    # 6: not owned (lake), both say water     -> unchanged
    tsk0 = [276.00, 257.39, 254.86, 255.50, 250.00, 270.00, 265.00]
    tsk = _start_publish(
        xice=[0.0, 0.81, 0.0, 0.1, 0.95, 0.0, 0.0],
        fice=[0.0, 0.0, 0.81, 0.81, 0.95, 0.0, 0.0],
        slmsk=[0, 0, 2, 2, 2, 0, 0],
        tsk=tsk0,
        sst_atm=[277.03, 277.03, 272.0, 272.0, 271.4, 280.0, 290.0],
        owned=[True, True, True, True, True, True, False],
        ofrac=[1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0],
    )
    np.testing.assert_allclose(tsk[0], 277.03, rtol=0, atol=1e-4)
    for i in (1, 2, 3, 4, 6):
        assert tsk[i] == np.float32(tsk0[i]), (i, float(tsk[i]), tsk0[i])
    np.testing.assert_allclose(tsk[5], 0.5 * 280.0 + 0.5 * 270.0, rtol=0, atol=1e-4)


def test_start_publish_without_gfs_masks_uses_mpas_xice(numpy_as_cupy):
    # no companion fields: MPAS xice alone decides, as before
    tsk0 = [276.0, 257.39]
    tsk = _start_publish(xice=[0.0, 0.81], fice=None, slmsk=None, tsk=tsk0,
                         sst_atm=[277.03, 277.03], owned=[True, True], ofrac=[1.0, 1.0])
    np.testing.assert_allclose(tsk[0], 277.03, rtol=0, atol=1e-4)
    assert tsk[1] == np.float32(257.39)

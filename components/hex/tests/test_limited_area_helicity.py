"""Limited-area MPAS-A v8.4.2 uses block-creator order even at one rank."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from woof.hex.mpasphys import resident_output_diagnostics_v842 as resident


@pytest.mark.parametrize("rank", [False, True])
@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("order", ["", "one-card", "native", "ntive"])
def test_helicity_order_at_bind(monkeypatch, rank, limited, order):
    monkeypatch.setenv("WOOF_HEX_UH_RANK_ORDER", order)
    # One vertex has a missing first neighbour. The first valid cell owns it.
    mesh = NS(verticesOnCell=np.array([[3, 1, 2], [2, 1, 0]]),
              nEdgesOnCell=np.array([3, 3]),
              cellsOnVertex=np.array([[1, -1, -1], [0, 1, -1],
                                      [1, 0, -1], [-1, 0, -1]]))
    fields = dict(verticesOnCell=mesh.verticesOnCell.T + 1,
                  nEdgesOnCell=mesh.nEdgesOnCell, cellsOnVertex=mesh.cellsOnVertex.T + 1,
                  indexToCellID=np.array([1, 2]))
    diag = object.__new__(resident.ResidentOutputDiagnostics)
    diag.session = NS(native=NS(get_field=lambda pool, key: fields[key]),
                      layout=NS(dimensions=dict(nCellsSolve=2, nCells=2, nVertices=4),
                                configs=dict(config_apply_lbcs=limited)),
                      device_pools=NS(cp=np))
    diag.halo = None
    if rank:
        execution = NS(inputs=[NS(partition_source_mesh=mesh)],
                       partition=NS(vertex_l2g=np.array([2, 0, 3, 1])))
        diag.halo = NS(execution=execution, exchange_pressure=Mock(),
                       vertex_order=lambda: np.array([1, 3, 0, 2]))
    # Isolate bind from the writer and device allocation.
    monkeypatch.setattr(resident, "DiagnosticsUtils", Mock())
    monkeypatch.setattr(resident, "IsobaricDiagnostics", Mock())
    diag.pools, diag.views = {}, []
    diag._convective_pools = dict
    driver = NS(vertex_order=None)
    diag._new_convective = lambda: NS(driver=driver, setup=Mock())
    if rank and order == "ntive":
        with pytest.raises(ValueError, match="WOOF_HEX_UH_RANK_ORDER"):
            diag.bind(Mock())
        return
    diag.bind(Mock())
    if rank and order == "native":
        np.testing.assert_array_equal(driver.vertex_order, [3, 1, 2, 0])
    elif limited:
        np.testing.assert_array_equal(driver.vertex_order, [2, 3, 0, 1] if rank else [3, 1, 2, 0])
    elif rank:
        np.testing.assert_array_equal(driver.vertex_order, [1, 3, 0, 2])
    else:
        assert driver.vertex_order is None

"""Grell-Freitas stays out of the cells that resolve their own storms (row 17 of the 20 Dec 2026 list).

THE BREAKAGE (0.7.14): a plain 800 m or 937 m region, and a zoom globe's 1 to 3 km centre, ran the convection scheme in
every cell, where the help said it was off.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import gf_mpas_v842 as gf

OFF_BELOW = "config_hex_convection_off_below_m"


def _options(*flags):
    from woof.hex.cli import build_parser
    from woof.hex.mpasphys.forecast_v842 import native_route
    arguments = build_parser().parse_args(["forecast", "--mesh", "m", "--init", "i", "--physics-suite=convection_permitting",
                                           "--physics-mode=correct", "--physics-profile=hrrr-like-aerosol", *flags])
    arguments.init = None
    return native_route(arguments)[0].options


def test_the_storm_physics_carries_the_limit_and_a_named_scheme_runs_everywhere():
    """4 km since the six radar cases of 21 Dec 2026: a 3 km region is wholly without the scheme, as HRRR is."""
    assert _options()[OFF_BELOW] == 4000
    assert OFF_BELOW not in _options("--physics=config_convection_scheme=cu_grell_freitas")


class _Provider(dict):
    pass


def _cells(monkeypatch, spacing, below=3000.0):
    """coarse_cells on NumPy arrays: a mesh of these spacings whose finest cells have density 1."""
    monkeypatch.setitem(sys.modules, "cupy", np)
    spacing = np.asarray(spacing, dtype=np.float64)
    finest = float(spacing.min())
    provider = _Provider(mesh={"meshDensity": np.asarray((finest / spacing) ** 4, dtype=np.float32)},
                         configs={"config_len_disp": finest})
    provider.session = SimpleNamespace(layout=SimpleNamespace(dimensions={"nCellsSolve": spacing.size}))
    return gf.coarse_cells(provider, SimpleNamespace(options={OFF_BELOW: below} if below else {}))


def test_the_limit_is_per_cell_and_a_mesh_at_the_limit_is_whole(monkeypatch, capsys):
    mask, count = _cells(monkeypatch, [937.5, 1500.0, 2999.0, 3000.0, 3500.0, 60000.0])
    assert mask.tolist() == [False, False, False, True, True, True] and count == 3
    assert "runs in 3 of 6 cells; the 3 finer than 3 km" in capsys.readouterr().out
    assert _cells(monkeypatch, [3000.0] * 5) is None          # a stated 3 km mesh is wholly on one side
    assert _cells(monkeypatch, [2900.0] * 5)[1] == 0
    assert _cells(monkeypatch, [800.0, 60000.0], below=None) is None
    assert _cells(monkeypatch, [3000.0] * 5, below=4000.0)[1] == 0
    assert _cells(monkeypatch, [4000.0] * 5, below=4000.0) is None


def test_the_cells_the_scheme_skips_come_after_every_cell_it_runs_in(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", np)
    diag = {"raincv": np.array([0, 1, 0, 2, 0, 3], np.float32), "k22_shallow": np.array([4, 0, 0, 0, 0, 0], np.int32)}
    cells = np.array([True, False, True, True, False, True])
    assert gf.activity_order(diag, 6, cells).tolist() == [3, 5, 0, 2, 1, 4]


@pytest.mark.gpu
def test_the_card_gives_the_coarse_cells_their_own_words_and_the_fine_ones_none():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception as error:  # no driver on this machine
        pytest.skip(f"no CUDA device: {error}")
    from woof.hex.mpasphys.gf_lanes import LANES
    fixture = np.load(Path(__file__).parent / "mpas_gf_v842" / "zoom_columns.npz")
    n = 263
    pick = np.arange(n) % len(fixture["kpbl"])
    levels, surface, kpbl = (cp.asarray(np.ascontiguousarray(fixture[k][pick])) for k in ("levels", "surface", "kpbl"))
    words = dict(control=fixture["control"], constants=fixture["constants"])
    whole = gf.launch_columns(levels, surface, kpbl, **words)
    cells = cp.asarray(np.arange(n) % 3 != 1)
    count = int(cells.sum())
    order = cp.concatenate([cp.flatnonzero(cells), cp.flatnonzero(~cells)]).astype(cp.int32)
    nz, slabs = levels.shape[2], (n + LANES - 1) // LANES
    lanes = cp.zeros((slabs * LANES, 15, nz), dtype=cp.float32)
    lanes[:n] = levels[order]
    lanes = cp.ascontiguousarray(lanes.reshape(slabs, LANES, 15, nz).transpose(0, 2, 3, 1))
    part = gf.launch_columns(lanes, surface, kpbl, lanes=True, order=order, count=count, **words)
    for name in ("levels", "surface", "integer"):
        assert cp.array_equal(part[name][cells].view(cp.uint32), whole[name][cells].view(cp.uint32)), name
        assert not part[name][~cells].any(), name
    assert bool(whole["surface"][~cells].any())  # the skipped columns had convection to leave out

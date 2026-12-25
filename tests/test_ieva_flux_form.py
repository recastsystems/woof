"""Fast numerics' IEVA rows (woof/core/ieva.py, declared difference (5)).

WRF 4.7.1's implicit vertical advection carries two defects that fast
numerics, the default, corrects and strict numerics keeps word for word
(tests/test_zadvect_implicit.py grades WRF's rows):

* ``CALC_MUT_NEW`` subtracts ``sum divv`` where ``divv = msftx*div/rdnw``
  and ``rdnw < 0``, so its column-mass estimate moves against the acoustic
  step's (``advance_mu_t``: ``mu + dts*(sum dnw*msftx*msfty*div +
  mu_tend)``);
* the s/u/v solves divide each row's coefficients by that row's own new
  mass while the unknown is the coupled increment, so under the hybrid
  coordinate the flux a level passes up is not the flux the next level
  takes in, and the column total of a pure vertical redistribution moves.

The fixture is WRF's own (tests/data/ieva_wrf471.npz: a specified domain
with map factors, hybrid levels and vertical Courant numbers to 3.5).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

FIXTURE = Path(__file__).parent / "data" / "ieva_wrf471.npz"


def _fixture():
    with np.load(FIXTURE) as packed:
        data = {name: np.asarray(packed[name]) for name in packed.files}
    meta = [str(x) for x in data["meta"]]
    nx, ny, nz = int(meta[0]), int(meta[1]), int(meta[2])
    return data, nx, ny, nz, float(meta[4]), float(meta[7])


def _column_leak(after, before, dnw):
    """Per column: |sum_k dnw*(after - before)| / sum_k |dnw*(after -
    before)|, the share of the implicit tendency that does not cancel in
    the column (a pure vertical redistribution sums to zero)."""
    d = (np.asarray(after, np.float64) - np.asarray(before, np.float64))
    w = dnw.reshape((-1,) + (1,) * (d.ndim - 1)) * d
    total = np.abs(w).sum(axis=0)
    keep = total > 0
    return (np.abs(w.sum(axis=0))[keep] / total[keep])


def test_fast_numerics_selects_the_corrected_rows_and_strict_keeps_wrf(
        monkeypatch):
    from woof import numerics
    from woof.core import ieva

    monkeypatch.setattr(ieva, "WRF_EXACT", False)
    assert ieva._FLUX_FORM is None
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    assert ieva.flux_form() is True            # the default
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert ieva.flux_form() is False
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(ieva, "WRF_EXACT", True)
    assert ieva.flux_form() is False


@requires_gpu
def test_default_rows_keep_every_column_total_on_hybrid_levels():
    """The breakage this prevents: WRF's rows leak 0.3 to 0.8 percent of
    the scalar's implicit vertical flux out of every column of the
    fixture (up to 5 percent of theta's), because the flux a level passes
    up is divided by its own mass and the one the next level takes in by
    the next level's.  The corrected rows must keep each column's
    total of theta, a scalar, u and v to rounding."""
    import cupy as cp

    from test_zadvect_implicit import _kernel_results

    data, nx, ny, nz, dt, dt_s = _fixture()
    dnw = 1.0 / data["rdnw"].astype(np.float64)
    results = _kernel_results(cp, flux_form=True)
    assert int(np.count_nonzero(results["wwI"][0])) > 0
    rows = {
        "q_tend": ("q_tend_explicit", (nz, ny, nx), (slice(None),) * 3),
        "rth_t": ("rth_t_explicit", (nz, ny, nx), (slice(None),) * 3),
        "ru_t": ("ru_t_explicit", (nz, ny, nx + 1),
                 (slice(None), slice(None), slice(1, nx))),
        "rv_t": ("rv_t_explicit", (nz, ny + 1, nx),
                 (slice(None), slice(1, ny), slice(None))),
    }
    for name, (explicit, shape, region) in rows.items():
        after = results[name][0].reshape(shape)[region]
        before = data[explicit].reshape(shape)[region]
        leak = _column_leak(after, before, dnw)
        assert leak.size > 0, name
        assert leak.max() < 2e-5, (
            f"{name}: {leak.max():.3e} of a column's implicit tendency "
            "does not cancel")


@requires_gpu
def test_wrf_rows_leak_on_the_same_fixture():
    """The recorded defect: WRF's own rows, run on the same fixture, leak
    well above rounding (this is what strict numerics keeps)."""
    import cupy as cp

    from test_zadvect_implicit import _kernel_results

    data, nx, ny, nz, dt, dt_s = _fixture()
    dnw = 1.0 / data["rdnw"].astype(np.float64)
    results = _kernel_results(cp, flux_form=False)
    leak_q = _column_leak(results["q_tend"][0], data["q_tend_explicit"]
                          .reshape(nz, ny, nx), dnw)
    leak_t = _column_leak(results["rth_t"][0], data["rth_t_explicit"]
                          .reshape(nz, ny, nx), dnw)
    assert leak_q.max() > 1e-3 and leak_t.max() > 1e-2


@requires_gpu
def test_default_rows_are_wrf_on_sigma_levels_without_map_factors(
        monkeypatch):
    """Where WRF's rows are consistent (sigma levels, no map factor, the
    same column-mass estimate) the corrected rows solve the same system
    multiplied through by the mass: the same tendencies to rounding."""
    import cupy as cp

    from woof.core import ieva
    from test_zadvect_implicit import _kernel_results

    data, nx, ny, nz, dt, dt_s = _fixture()
    sigma = {
        "c1h": np.ones(nz), "c2h": np.zeros(nz),
        "c1f": np.ones(nz + 1), "c2f": np.zeros(nz + 1),
        "msft": np.ones((ny, nx)), "msfu": np.ones((ny, nx + 1)),
        "msfv": np.ones((ny + 1, nx)),
        # One column mass throughout (stage, time n and the estimate), so
        # the w row's boundary increments are the same in both forms.
        "mut": data["mut_old"],
    }
    # The same column-mass estimate in both: mut_old itself.
    monkeypatch.setattr(ieva, "column_mass_new",
                        lambda state, cfg, mut, mut_old, dt: mut_old.copy())
    wrf = _kernel_results(cp, flux_form=False, overrides=sigma)
    mine = _kernel_results(cp, flux_form=True, overrides=sigma)
    for name in ("q_tend", "rth_t", "ru_t", "rv_t", "rw_t"):
        a, shape, region = mine[name]
        b = wrf[name][0]
        a = a.reshape(shape)[region].astype(np.float64)
        b = b.reshape(shape)[region].astype(np.float64)
        scale = np.abs(b).max()
        assert scale > 0, name
        assert np.abs(a - b).max() <= 2e-5 * scale, (
            f"{name}: {np.abs(a - b).max() / scale:.3e} of its scale off "
            "WRF's rows on sigma levels")


@requires_gpu
def test_column_mass_estimate_moves_with_the_acoustic_step():
    """The breakage this prevents: CALC_MUT_NEW's estimate moved every
    column's mass against its horizontal mass-flux divergence (dnw < 0,
    then subtracted), so a column whose faces import mass was estimated to
    lose it.  The corrected estimate is advance_mu_t's integral,
    msft**2 * sum_k dnw*div + rmu_t, with the forced frame row left to
    rmu_t."""
    import cupy as cp

    from test_zadvect_implicit import _kernel_results

    data, nx, ny, nz, dt, dt_s = _fixture()
    f = np.float64
    c1h, c2h = data["c1h"].astype(f), data["c2h"].astype(f)
    dnw = 1.0 / data["rdnw"].astype(f)
    msft = data["msft"].reshape(ny, nx).astype(f)
    msfu = data["msfu"].reshape(ny, nx + 1).astype(f)
    msfv = data["msfv"].reshape(ny + 1, nx).astype(f)
    u = data["u"].reshape(nz, ny, nx + 1).astype(f)
    v = data["v"].reshape(nz, ny + 1, nx).astype(f)
    mut = data["mut"].reshape(ny, nx).astype(f)
    mut_old = data["mut_old"].reshape(ny, nx).astype(f)
    # The face masses of a specified domain (ieva.stage_face_masses).
    mux = np.empty((ny, nx + 1)); muy = np.empty((ny + 1, nx))
    mux[:, 1:nx] = 0.5 * (mut[:, 1:] + mut[:, :-1])
    mux[:, 0], mux[:, nx] = mut[:, 0], mut[:, -1]
    muy[1:ny] = 0.5 * (mut[1:] + mut[:-1])
    muy[0], muy[ny] = mut[0], mut[-1]
    dx = float(data["meta"][5])
    fu = (c1h[:, None, None] * mux[None] + c2h[:, None, None]) * u / msfu
    fv = (c1h[:, None, None] * muy[None] + c2h[:, None, None]) * v / msfv
    div = (fu[:, :, 1:] - fu[:, :, :-1]) / dx + (fv[:, 1:] - fv[:, :-1]) / dx
    expect = mut_old + dt * msft ** 2 * (dnw[:, None, None] * div).sum(0)
    expect[0], expect[-1], expect[:, 0], expect[:, -1] = (
        mut_old[0], mut_old[-1], mut_old[:, 0], mut_old[:, -1])

    got = _kernel_results(cp, flux_form=True)["mut_new"][0].astype(f)
    inner = (slice(1, ny - 1), slice(1, nx - 1))
    step_expect = (expect - mut_old)[inner].ravel()
    step_got = (got - mut_old)[inner].ravel()
    assert np.corrcoef(step_got, step_expect)[0, 1] > 0.9999
    assert np.abs(step_got - step_expect).max() <= (
        1e-4 * np.abs(step_expect).max())
    ring = np.ones((ny, nx), bool)
    ring[inner] = False
    assert np.array_equal(got[ring], mut_old[ring].astype(np.float32))


@requires_gpu
def test_a_column_without_implicit_flux_keeps_its_explicit_tendency(monkeypatch):
    """The breakage this prevents: the solves pass over a column that carries no implicit flux (most of a storm-scale
    domain), and one passed over by mistake, or solved into its neighbour, is a lost or doubled vertical transport.
    The quiet half keeps its explicit tendencies word for word and the other half the words of the full solve."""
    import cupy as cp

    from woof.core import ieva
    from test_zadvect_implicit import _kernel_results

    data, nx, ny, nz, dt, dt_s = _fixture()
    edge, split = nx // 2, ieva.split_omega
    full = _kernel_results(cp, flux_form=True)
    assert np.count_nonzero(full["wwI"][0].reshape(nz + 1, ny, nx)[:, :, edge + 1:]) > 0

    def quiet_half(*args):
        wwE, wwI = split(*args)
        wwI[:, :, edge:] = 0.0
        return wwE, wwI
    monkeypatch.setattr(ieva, "split_omega", quiet_half)
    got = _kernel_results(cp, flux_form=True)
    for name, explicit in {"q_tend": "q_tend_explicit", "rth_t": "rth_t_explicit", "ru_t": "ru_t_explicit",
                           "rv_t": "rv_t_explicit", "rph_t": "rph_t_explicit", "rw_t": "rw_t_explicit"}.items():
        after, shape, region = got[name]
        after, given, solved = (np.asarray(a, np.float32).reshape(shape) for a in (after, data[explicit], full[name][0]))
        np.testing.assert_array_equal(after[..., edge + 1:], given[..., edge + 1:], err_msg=name)
        np.testing.assert_array_equal(after[..., :edge - 1], solved[..., :edge - 1], err_msg=name)
        assert not np.array_equal(solved[..., edge + 1:], given[..., edge + 1:]), name

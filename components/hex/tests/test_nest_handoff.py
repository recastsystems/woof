import numpy as np
import pytest
from types import SimpleNamespace
from woof.hex.nest_handoff import updraft_helicity, strongest_storm


def test_helicity_integrates_only_updraft_and_partial_layers_above_terrain():
    z = np.array([0, 1500, 3500, 6000.])[:, None] + np.array([0, 800.])[None, :]
    vort = np.full((3, 2), .01)
    w = np.broadcast_to([10., -10.], (4, 2))
    np.testing.assert_allclose(updraft_helicity(vort, w, z), [300., 0.])
    with pytest.raises(ValueError, match='model top'):
        updraft_helicity(vort, w, z, top_m=7000)


def test_diagnosed_reflectivity_selects_native_peak_without_guess_position():
    mesh = SimpleNamespace(arrays=dict(areaCell=np.ones(2), latCell=np.deg2rad([35, 41]),
                                      lonCell=np.deg2rad([260, 272])))
    result = strongest_storm(mesh, None, None, None, reflectivity=np.array([[38, 45], [51, 60]]))
    assert result['cell'] == 1
    assert result['latitude'] == 41
    assert result['longitude'] == -88


def test_continuity_projection_preserves_rim_and_recovers_compatible_interior():
    from woof.hex.nest_handoff import balance_regional_mass_flux
    from woof.hex.moving_state import mass_flux_divergence

    # An open row, with a prescribed cell at each end and three free cells inside.
    cells = np.array([[-1, 0], [0, 1], [1, 2], [2, 3], [3, 4], [4, -1]])
    arrays = dict(cellsOnEdge=cells, edgesOnCell=np.column_stack((np.arange(5), np.arange(1, 6))),
                  nEdgesOnCell=np.full(5, 2), bdyMaskCell=np.array([1, 0, 0, 0, 1]),
                  areaCell=np.array([2., 3., 5., 7., 11.]),
                  dcEdge=np.ones(6), dvEdge=np.ones(6))
    ru = np.array([[1., 2., 4., 3., 2., 1.], [2., 5., 3., 6., 7., 9.]], np.float32)
    rw = np.array([[0., 0., 0., 0., 0.], [2., -3., 1., -2., 4.], [0., 0., 0., 0., 0.]], np.float32)
    before_w = rw.copy()
    vertical = SimpleNamespace(dzw=np.array([100., 200.]))
    vertical_divergence = np.diff(rw.astype(np.float64), axis=0) / vertical.dzw[:, None]

    intended = ru.copy()
    intended[:, 2:4] += [[.5, -.5], [2., -2.]]
    compatible = mass_flux_divergence(intended, arrays) + vertical_divergence
    expected = compatible.copy()
    expected[:, [0, 4]] += [[40., -50.], [-60., 30.]]
    expected[:, 1:4] += [[.125], [-.25]]  # incompatible with the prescribed net flux

    fixed, receipt = balance_regional_mass_flux(ru, rw, expected, vertical, arrays)
    healthy, _ = balance_regional_mass_flux(ru, rw, compatible, vertical, arrays)
    np.testing.assert_array_equal(healthy, intended)
    np.testing.assert_array_equal(fixed[:, [0, 1, 4, 5]], ru[:, [0, 1, 4, 5]])
    np.testing.assert_array_equal(fixed, intended)
    np.testing.assert_array_equal(fixed, healthy)
    np.testing.assert_array_equal(rw, before_w)
    assert receipt['fp64_solve_residual_abs_max'] < 1e-12
    assert receipt['total_divergence_error_after_rms'] < 1e-7

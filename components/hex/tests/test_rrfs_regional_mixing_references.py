from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import cuda_regional_forecast_rrfs as regional
from woof.hex import cuda_vertical_mixing_rrfs as mixing
from woof.hex import deformation_rrfs


def config(full, momentum=0.0, theta=0.0):
    return SimpleNamespace(config_mix_full=full, config_v_mom_eddy_visc2=momentum,
                           config_v_theta_eddy_visc2=theta)


@pytest.mark.parametrize('settings', [config(True, 1.0, 1.0), config(False)])
def test_unused_vertical_mixing_references_are_never_uploaded(settings):
    assert regional._prepare_vertical_mixing_references(None, settings, object(), None) == (None, None, None)


def test_perturbation_reference_buffers_preserve_inputs(monkeypatch):
    mesh = SimpleNamespace(angleEdge=np.ones(2, dtype=np.float32),
                           t_init=np.full((3, 2), 303, dtype=np.float32))
    cp = SimpleNamespace(asarray=np.asarray)
    trig = (np.array([0.25, 0.75], dtype=np.float32), np.array([0.1, 0.9], dtype=np.float32))
    monkeypatch.setattr(deformation_rrfs, 'initialize_edge_trigonometry_rrfs', lambda angles: trig)
    theta, cosine, sine = regional._prepare_vertical_mixing_references(cp, config(False, 1.0, 1.0), mesh, None)
    np.testing.assert_array_equal(theta, [[303, 303, 0]] * 3)
    np.testing.assert_array_equal(cosine, np.r_[trig[0], 0])
    np.testing.assert_array_equal(sine, np.r_[trig[1], 0])
    with pytest.raises(ValueError, match='supply its initialized pool words'):
        regional._prepare_vertical_mixing_references(cp, config(False, theta=1.0), object(), None)


@pytest.mark.parametrize('full', [True, False])
def test_vertical_kernels_receive_valid_pointers_with_or_without_references(monkeypatch, full):
    buffers = {}
    monkeypatch.setattr(mixing, 'kernel', lambda source, module, name, cache: (
        lambda grid, block, args: buffers.update({name: args})))
    mesh = SimpleNamespace(cells_on_edge=object())
    context = SimpleNamespace(u_init=object(), v_init=object())
    theta = np.empty((3, 2), dtype=np.float32)
    normal = np.empty((3, 4), dtype=np.float32)
    reference, cosine, sine = (None, None, None) if full else (object(), object(), object())
    mixing.apply_vertical_mixing_cuda_rrfs(
        mesh, context, config(full, 1.0, 1.0), zgrid=object(), normal=normal, vertical=object(),
        theta=theta, rho=theta, rho_edge=object(), rdzw=object(), rdzu=object(), theta_init=reference,
        edge_cos=cosine, edge_sin=sine, tend_u=object(), tend_w=object(), tend_theta=object())
    assert buffers['vertical_u_rrfs'][12] is (normal if full else cosine)
    assert buffers['vertical_u_rrfs'][13] is (normal if full else sine)
    assert buffers['vertical_cells_rrfs'][9] is (theta if full else reference)

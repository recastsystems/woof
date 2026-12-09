from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.cuda_les_v842 import ResidentLesV842


@pytest.mark.parametrize("padded", [False, True])
def test_les_writeback_matches_regional_and_global_strides(padded):
    cells, edges, levels = 3, 4, 2
    state = SimpleNamespace(
        scalars=np.full((2, levels, cells + padded), -7.0, dtype=np.float32),
        rho=None,
    )
    source = SimpleNamespace(scalars=np.full_like(state.scalars, -8.0))
    frame = {
        "ncells": cells,
        "nedges": edges,
        "les_model_opt": 2,
        "scalars": np.full((2, levels, cells + 1), 1.0, dtype=np.float32),
        "tend_scalars": np.full((2, levels, cells + 1), 2.0, dtype=np.float32),
        "tend_u_euler": np.ones((levels, edges + 1), dtype=np.float32, order="F"),
        "tend_w_euler": np.ones((levels + 1, cells + 1), dtype=np.float32, order="F"),
        "tend_theta_euler": np.ones((levels, cells + 1), dtype=np.float32, order="F"),
    }
    les = SimpleNamespace(
        cp=np, frame=frame, initialized=set(), set=lambda *_: None, exchange=lambda *_: None,
        dispatch=lambda *_: None, config=SimpleNamespace(config_mpas_cam_coef=0),
    )
    saved = SimpleNamespace(normal_velocity=None, vertical_velocity=None, theta_m=None,
                            exner=None, pressure_perturbation=None)
    diag = SimpleNamespace(tangential_velocity=None, h_edge=None, divergence=None, vorticity=None)
    driver = SimpleNamespace(atmosphere=SimpleNamespace(reference=SimpleNamespace(pressure_base=None)))
    ResidentLesV842.begin(driver=driver, self=les, state=state, saved=saved, diagnostics=diag,
                         moist=SimpleNamespace(qtot=None), sources=source, substep=1,
                         winds=SimpleNamespace(u_p=None, v_p=None))
    np.testing.assert_array_equal(state.scalars[..., :cells], 1.0)
    seed = np.zeros((levels, edges + padded), dtype=np.float32)
    tendencies = ResidentLesV842.tendencies(les, seed, source)
    np.testing.assert_array_equal(source.scalars[..., :cells], 2.0)
    assert [array.shape for array in tendencies] == [
        (levels, edges + padded), (levels + 1, cells + padded), (levels, cells + padded),
    ]
    assert all(array.flags.c_contiguous for array in tendencies)
    if padded:
        np.testing.assert_array_equal(state.scalars[..., -1], -7.0)
        np.testing.assert_array_equal(source.scalars[..., -1], -8.0)
        for array in tendencies:
            np.testing.assert_array_equal(array[..., -1], 0.0)

"""Strict standalone LES CUDA/native replays; run on one GPU."""
import os
from pathlib import Path
import pytest


@pytest.mark.gpu
def test_real_cuda_matches_pristine_mpas():
    reference=os.environ.get('MPAS_LES_NATIVE_REPLAY')
    if not reference:
        pytest.skip('set MPAS_LES_NATIVE_REPLAY and run on one GPU')
    from replay_les_v842 import cuda
    receipt=os.environ['MPAS_LES_RECEIPT']
    assert Path(reference).is_file()
    assert cuda(reference,receipt)==0


@pytest.mark.gpu
def test_coupled_cuda_matches_native_rk_slice():
    reference=os.environ.get('MPAS_LES_NATIVE_BOUNDARY')
    if not reference:
        pytest.skip('set MPAS_LES_NATIVE_BOUNDARY and run on one GPU')
    from replay_les_boundary_v842 import cuda
    assert cuda(reference,os.environ['MPAS_LES_BOUNDARY_RECEIPT'])==0


@pytest.mark.gpu
def test_native_subnormal_input_survives_and_ftz_control_fails():
    reference=os.environ.get('MPAS_LES_NATIVE_REPLAY')
    if not reference:
        pytest.skip('set MPAS_LES_NATIVE_REPLAY and run on one GPU')
    from replay_les_subnormal_v842 import run
    assert run(reference,os.environ['MPAS_LES_SUBNORMAL_RECEIPT'])==0


@pytest.mark.gpu
@pytest.mark.parametrize("levels", [5, 55, 118])
def test_warp_levels_against_column_launcher(monkeypatch, levels):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1 or cp.cuda.runtime.is_hip:
            pytest.skip("The LES comparison needs a CUDA GPU")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))

    import numpy as np
    from woof.hex.mixing_v842_les import LesDissipationV842, ROUTINES
    from replay_les_v842 import fixtures, subnormal_fixtures

    monkeypatch.delenv("WOOF_HEX_LES_WARP_LEVELS", raising=False)
    column_launcher = LesDissipationV842()
    monkeypatch.setenv("WOOF_HEX_LES_WARP_LEVELS", "1")
    warp_launcher = LesDissipationV842()
    rows = fixtures(levels)
    if levels == 5:
        from itertools import chain
        rows = chain(rows, subnormal_fixtures())

    for routine, case, values in rows:
        fields = ROUTINES[routine]["fields"]

        def run(launcher):
            arguments = {
                name: cp.array(value, order="F") if value.ndim else value.item()
                for name, value in values.items()
            }
            launcher.call(routine, **arguments)
            return {
                name: cp.asnumpy(arguments[name]).view("u4")
                for name, field in fields.items()
                if field["intent"] != "in" and isinstance(arguments[name], cp.ndarray)
            }

        reference = run(column_launcher)
        result = run(warp_launcher)
        for name in reference:
            np.testing.assert_array_equal(result[name], reference[name],
                                          err_msg=f"{routine} case {case} {name}")

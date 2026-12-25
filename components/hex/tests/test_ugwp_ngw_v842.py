"""UGWP native source replay and boundary contract checks.

Native builds/replay are enabled by MPAS_UGWP_ORACLE_WORK and occur in lane
scratch. GPU replay is explicitly enabled and must run under the GPU queue.
"""
import importlib.util
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys

import pytest

from woof.hex.mpasphys.ugwp_ngw_v842 import DIAGNOSTIC_FIELDS, NgwResult, STREAM_CONTRACT


def test_temperature_diagnostics_are_distinct_from_theta_tendency():
    # This boundary matters: driver rthblten is theta, dtdt_ngw is temperature.
    fields = [object() for _ in range(12)]
    result = NgwResult(*fields)
    assert result.diagnostics(False) == {}
    assert result.diagnostics(True) == dict(zip(DIAGNOSTIC_FIELDS, fields[3:6]))
    assert result.dtdt_ngw is not result.rthblten
    assert STREAM_CONTRACT['output'] == 'diag_ugwp'
    assert STREAM_CONTRACT['input_fields'] == ('LATS', 'DAYS', 'ABSMF')


def _compare(tmp_path, *more):
    """Differing words of every array of every case, this tree's column against MPAS's own Fortran."""
    directory = Path(__file__).parent / 'ugwp_ngw_native'
    if not shutil.which('g++'):
        pytest.skip('requires g++ to compile the wave column for the processor')
    spec = importlib.util.spec_from_file_location('ugwp_build_host', directory / 'build_host.py')
    build_host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_host)
    receipt = tmp_path / 'receipt.json'
    subprocess.run([sys.executable, str(directory / 'compare_standalone.py'), *more, '--defect-probes', '--work',
                    os.environ['MPAS_UGWP_ORACLE_WORK'], '--host', str(build_host.build(tmp_path)),
                    '--receipt', str(receipt)], check=True)
    cases = json.loads(receipt.read_text())['cases']
    assert len(cases) == 16 and all(case['arrays'] for case in cases)
    return {(case['case'], name): row['differing_words'] for case in cases for name, row in case['arrays'].items()
            if row['differing_words']}


native = pytest.mark.skipif(not os.environ.get('MPAS_UGWP_ORACLE_WORK'), reason='standalone native build not requested')


@native
def test_whole_default_operator_against_strict_mpas(tmp_path):
    assert _compare(tmp_path) == {}


@native
@pytest.mark.gpu
def test_cuda_whole_default_operator_against_strict_mpas(tmp_path, monkeypatch):
    pytest.importorskip('cupy')
    monkeypatch.setenv('WOOF_HEX_NUMERICS', 'strict')
    assert _compare(tmp_path, '--gpu') == {}


@pytest.mark.skipif(not os.environ.get('MPAS_UGWP_REAL_REPLAY'), reason='published real native capture replay not requested')
def test_real_native_driver_columns():
    config = json.loads(Path(os.environ['MPAS_UGWP_REAL_REPLAY']).read_text())
    command = [sys.executable, str(Path(__file__).parent/'ugwp_ngw_native/compare_real.py')]
    for name, value in config.items():
        command.extend(['--'+name.replace('_','-'),str(value)])
    subprocess.run(command,check=True)
    receipt = json.loads(Path(config['receipt']).read_text())
    assert all(a['differing_words'] == 0 for case in receipt['cases'] for a in case['arrays'].values())

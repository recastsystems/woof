"""The Noah-MP licence stubs are the clean-room ones, and MPAS builds against them with physics_noahmp absent.

The breakage this prevents: a Noah-MP stub that carries text from the UCAR-licensed Noah-MP v5 sources, or a
stub build that silently compiles Noah-MP itself.  The stubs were written from MPAS-Model BSD driver files only
(record: ENGINE-3015-0707-2026-12-11/hex/CLEANSTUB.md).

The build test runs when WOOF_HEX_MPAS_V842 (an MPAS-Model f34984b2 checkout) and, for the fork,
WOOF_HEX_MPAS_RRFS (an RRFSx/MPAS-Model 1d6e370e checkout) name source trees with
src/core_atmosphere/physics/physics_noahmp absent, and mpif90 is on PATH; the v8.4.2 build also needs
WOOF_HEX_PNETCDF.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

BACKEND = Path(__file__).resolve().parents[1] / 'tools' / 'native_physics_reference' / 'backend'
STUBS = {'v842': BACKEND / 'licence_stub_noahmp.F90', 'rrfs': BACKEND / 'rrfs' / 'licence_stub_noahmp.F90'}
HEADER = 'Written clean-room from MPAS-Model BSD driver files; contains no Noah-MP code.'
MESSAGE = 'Noah-MP is not included in this build (licence stub); see licences'
# The modules and routines MPAS's BSD driver files USE and CALL (mpas_atmphys_vars.F,
# mpas_atmphys_driver_lsm_noahmp.F, mpas_atmphys_lsm_noahmpinit.F, mpas_atmphys_lsm_noahmpfinalize.F).
ROUTINES = {'NoahmpDriverMainMod': 'NoahmpDriverMain', 'NoahmpInitMainMod': 'NoahmpInitMain',
            'NoahmpIOVarInitMod': 'NoahmpIOVarInitDefault', 'NoahmpIOVarFinalizeMod': 'NoahmpIOVarFinalizeDefault',
            'NoahmpReadTableMod': 'NoahmpReadTable'}
MODULES = {'NoahmpIOVarType', 'NoahmpReadNamelistMod', *ROUTINES}


@pytest.mark.parametrize('tree', sorted(STUBS))
def test_stub_carries_the_clean_room_header_and_apache_licence(tree):
    text = STUBS[tree].read_text()
    head = text.splitlines()[:20]
    assert head[0] == '! SPDX-License-Identifier: Apache-2.0'
    assert '! ' + HEADER in head


@pytest.mark.parametrize('tree', sorted(STUBS))
def test_stub_provides_the_driver_modules_and_every_routine_stops(tree):
    text = STUBS[tree].read_text()
    provided = set(re.findall(r'^\s*module\s+(?!procedure\b)(\w+)\s*$', text, re.I | re.M))
    assert MODULES <= provided
    bodies = re.findall(r'^\s*subroutine\s+(\w+)\s*\(.*?\n(.*?)^\s*end\s+subroutine', text, re.I | re.M | re.S)
    named = {name: body for name, body in bodies}
    for routine in ROUTINES.values():
        assert "call noahmp_licence_stub_stop('" + routine + "')" in named[routine]
    assert MESSAGE in named['noahmp_licence_stub_stop']
    assert 'error stop' in named['noahmp_licence_stub_stop']


LIBRARY = {'v842': 'libmpasphys_native.so', 'rrfs': 'libmpasphys_native_rrfs.so'}


def _build(tree, source, work, pnetcdf):
    builder = BACKEND / ('rrfs/build.py' if tree == 'rrfs' else 'build.py')
    assert not (source / 'src/core_atmosphere/physics/physics_noahmp').exists(), 'source must not hold physics_noahmp'
    subprocess.run([sys.executable, str(builder), '--source', str(source), '--work', str(work),
                    *(['--pnetcdf', pnetcdf] if pnetcdf else []),
                    '--no-oracle-transport', '--jobs', '4', '--licence-stub', 'noahmp'], check=True)
    receipt = json.loads((work / 'build-receipt.json').read_text())
    assert receipt['status'] == 'built'
    stub = receipt['licence']['stubbed']['noahmp']
    assert stub['stub_source_sha256'] == hashlib.sha256(STUBS[tree].read_bytes()).hexdigest()
    assert not any('physics_noahmp' in name for name in receipt['sources'])
    assert 'licence_stubs/licence_stub_noahmp.F90' in receipt['sources']
    assert (work / LIBRARY[tree]).is_file()


# MPAS v8.4.2's framework I/O needs PnetCDF (WOOF_HEX_PNETCDF, an install prefix built with the same MPI).
@pytest.mark.parametrize('tree,env', [('v842', 'WOOF_HEX_MPAS_V842'), ('rrfs', 'WOOF_HEX_MPAS_RRFS')])
def test_mpas_builds_against_the_stub_with_physics_noahmp_absent(tree, env, tmp_path):
    source = os.environ.get(env)
    pnetcdf = os.environ.get('WOOF_HEX_PNETCDF')
    if not source or shutil.which('mpif90') is None or (tree == 'v842' and not pnetcdf):
        pytest.skip(f'{env}, mpif90 (and WOOF_HEX_PNETCDF for v8.4.2) are needed for the stub build')
    _build(tree, Path(source).resolve(), tmp_path / 'work', pnetcdf)

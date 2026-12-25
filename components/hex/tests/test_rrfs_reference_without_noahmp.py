"""The kit that builds the native RRFS-MPAS reference never writes or compiles Noah-MP v5.0.

21 Dec 2026: ``make_ref.sh`` checked the whole fork out and the build compiled its ``physics_noahmp`` (a licence that
allows no sale) into every reference program, though the hrrrv5 suite never calls it. The programs of record were deleted for
it, and the whole-forecast comparison against NOAA's code could not be run again.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOAHMP = 'src/core_atmosphere/physics/physics_noahmp'


def _git(folder, *words):
    return subprocess.run(['git', '-C', str(folder), '-c', 'user.name=t', '-c', 'user.email=t@localhost.invalid', *words],
                          check=True, capture_output=True, text=True).stdout.strip()


def _repo(folder, files):
    folder.mkdir(parents=True)
    _git(folder, 'init', '-q')
    _git(folder, 'config', 'uploadpack.allowFilter', 'true')
    _git(folder, 'config', 'uploadpack.allowAnySHA1InWant', 'true')
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    _git(folder, 'add', '-A')
    _git(folder, 'commit', '-q', '-m', 'x')
    return _git(folder, 'rev-parse', 'HEAD')


def test_the_reference_sources_and_the_build_tree_hold_the_stub_and_not_noahmp(tmp_path):
    model = tmp_path / 'up/model'
    commit = _repo(model, {'Makefile': 'all:\n', f'{NOAHMP}/src/stand_in.F90': 'not for sale\n',
                           'src/core_atmosphere/physics/mpas_atmphys_vars.F': 'driver\n'})
    sub = _repo(tmp_path / 'up/sub', {'a.F90': 'sub\n'})
    data = _repo(tmp_path / 'up/data', {'t.TBL': 'table\n'})
    kit = tmp_path / 'kit'
    shutil.copytree(ROOT / 'tools/rrfs_44c0849_reference', kit)
    part = 'src/core_atmosphere/physics/physics_noaa/RUCLSM'
    (kit / 'SOURCE-PINS.json').write_text(json.dumps(dict(
        model_url=model.as_uri(), model_commit=commit, mpas_data_url=(tmp_path / 'up/data').as_uri(), mpas_data_commit=data,
        submodules=[dict(path=part, url=(tmp_path / 'up/sub').as_uri(), commit=sub)])))
    ref = tmp_path / 'REF'
    subprocess.run(['bash', str(kit / 'make_ref.sh'), str(ref)], check=True, capture_output=True, text=True)
    checkout = ref / 'src/MPAS-Model'
    assert (checkout / 'src/core_atmosphere/physics/mpas_atmphys_vars.F').is_file() and (checkout / part / 'a.F90').is_file()
    assert not (checkout / NOAHMP).exists()

    sys.path.insert(0, str(ROOT / 'tools/native_physics_reference'))
    from rrfs import prepare_build
    build = tmp_path / 'build'
    build.mkdir()
    prepare_build.export(checkout, build, commit)
    assert (build / 'Makefile').is_file() and not (build / NOAHMP).exists()
    prepare_build.licence_stub(build)
    held = sorted(p.name for p in (build / NOAHMP).rglob('*') if p.is_file())
    assert held == ['Makefile', 'Makefile', 'Makefile', 'licence_stub_noahmp.F90']
    assert 'Apache-2.0' in (build / NOAHMP / 'drivers/mpas/licence_stub_noahmp.F90').read_text()

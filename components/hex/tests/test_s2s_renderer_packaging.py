"""Reject a wheel input that would resolve an older ensemble renderer."""
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest


def test_prebuilt_requires_matching_ensemble_sibling(monkeypatch, tmp_path):
    root = Path(__file__).parents[1]
    module = ast.parse((root/'setup.py').read_text())
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef)
                    and node.name == 's2s_renderer_bridge')
    namespace = {'Path': Path, 'hashlib': hashlib, 'json': json, '_EXE': ''}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'setup.py', 'exec'), namespace)
    binary = tmp_path/'rw_wrfbatch'
    binary.write_bytes(b'test renderer')
    sibling = tmp_path/'rw_ensbatch'
    expected = b'matching ensemble renderer'
    sha = lambda data: hashlib.sha256(data).hexdigest()
    record = {'bridges': {'rw_wrfbatch': {
        'patches': {p.name: sha(p.read_bytes()) for p in (root/'docs/s2s/engine-patches').glob('*.patch')},
            'recipe_sha256': sha((root/'tools/build_s2s_diagnostics.sh').read_bytes()),
        'sha256': sha(binary.read_bytes()), 'ensemble_renderer': {'sha256': sha(expected)}}}}
    (tmp_path/'provenance.json').write_text(json.dumps(record))
    monkeypatch.setenv('WOOF_HEX_ENGINE_BRIDGES', str(tmp_path))
    for payload in (None, b'stale engine sibling'):
        if payload is not None:
            sibling.write_bytes(payload)
        with pytest.raises(SystemExit, match='matching S2S renderer'):
            namespace['s2s_renderer_bridge'](root)
    sibling.write_bytes(expected)
    with pytest.raises(SystemExit, match='matching S2S diagnostics'):
        namespace['s2s_renderer_bridge'](root)
    reducer = tmp_path/'rw_s2s'
    reducer.write_bytes(b'test native reducer')
    record['bridges']['rw_wrfbatch']['diagnostics'] = {
        'rw_s2s_sha256':sha(reducer.read_bytes()),
        'reducer_lock_sha256':sha((root/'tools/rustwx/Cargo.lock').read_bytes()),
        'reducer_sources':{str(p.relative_to(root)):sha(p.read_bytes()) for p in sorted(
            (root/'tools/rustwx/crates/rw-s2s').rglob('*.rs'))},
        'renderer_source_sha256':sha((root/'tools/s2s_renderer/s2s_diagnostics.rs').read_bytes())}
    (tmp_path/'provenance.json').write_text(json.dumps(record))
    # render-anywhere item 51: rw_hex_points ships beside the renderer, by the renderer's receipt.
    points = tmp_path/'rw_hex_points'
    with pytest.raises(SystemExit, match='matching sounding renderer'):
        namespace['s2s_renderer_bridge'](root)
    points.write_bytes(b'engine wheel sounding renderer')
    record['bridges']['rw_wrfbatch']['points_renderer'] = {'sha256': sha(b'this tree sounding renderer')}
    (tmp_path/'provenance.json').write_text(json.dumps(record))
    with pytest.raises(SystemExit, match='matching sounding renderer'):
        namespace['s2s_renderer_bridge'](root)
    points.write_bytes(b'this tree sounding renderer')
    # ad7556070: rw_soundings (the column-store writer) ships beside the renderer by the same receipt; a missing or stale
    # one is refused by name (the hand rehearsal hand-070h, 26 Nov 2026, found this success path never given one).
    soundings = tmp_path/'rw_soundings'
    with pytest.raises(SystemExit, match='matching column-store writer'):
        namespace['s2s_renderer_bridge'](root)
    soundings.write_bytes(b'engine wheel column-store writer')
    record['bridges']['rw_wrfbatch']['click_soundings'] = {'sha256': sha(b'this tree column-store writer')}
    (tmp_path/'provenance.json').write_text(json.dumps(record))
    with pytest.raises(SystemExit, match='matching column-store writer'):
        namespace['s2s_renderer_bridge'](root)
    soundings.write_bytes(b'this tree column-store writer')
    # The globe line's column companion and path walker ship beside the renderer by the same receipt (setup.py); each
    # missing or stale one is refused by name.
    for program, key in (('rw_mpas_columns', 'section_columns'), ('rw_hexpath', 'hex_path')):
        with pytest.raises(SystemExit, match=f'{program} prebuilt lacks the matching renderer receipt'):
            namespace['s2s_renderer_bridge'](root)
        (tmp_path/program).write_bytes(b'stale ' + program.encode())
        record['bridges']['rw_wrfbatch'][key] = {'sha256': sha(b'this tree ' + program.encode())}
        (tmp_path/'provenance.json').write_text(json.dumps(record))
        with pytest.raises(SystemExit, match=f'{program} prebuilt lacks the matching renderer receipt'):
            namespace['s2s_renderer_bridge'](root)
        (tmp_path/program).write_bytes(b'this tree ' + program.encode())
    assert namespace['s2s_renderer_bridge'](root) == binary
    reducer.write_bytes(b'stale native reducer')
    with pytest.raises(SystemExit, match='matching S2S diagnostics'):
        namespace['s2s_renderer_bridge'](root)


def recipe():
    return (Path(__file__).parents[1]/'tools/build_s2s_diagnostics.sh').read_text(encoding='utf-8')


def test_the_recipe_applies_every_renderer_patch_from_0042_by_name():
    """The receipt lists every patch file of the folder, so a file the recipe does not apply would be recorded as built
    in. 0027 to 0041 are applied by one loop over the folder; each later one has its own step."""
    folder = Path(__file__).parents[1]/'docs/s2s/engine-patches'
    commands = '\n'.join(line for line in recipe().splitlines() if not line.lstrip().startswith('#'))
    later = [p.name for p in sorted(folder.glob('*.patch')) if int(p.name[:4]) >= 42]
    assert later and [name for name in later if name not in commands] == []
    for name in later:
        variable = re.search(r'^(p\d+)="\$root/docs/s2s/engine-patches/' + re.escape(name) + '"$', commands, re.M)
        assert variable, name
        assert re.search(r'(patch -p1|git apply)[^\n]*"\$' + variable[1] + '"', commands), name


WORDS = ['height-lines', 'label-decimal', 'contours-end-at-frame', 'barbs-by-cells-shown', 'mesh-difference-range',
         'quivers', 'curved-quivers']


@pytest.mark.parametrize('lacking', [None, 'the flag itself', *WORDS])
def test_the_recipe_stops_on_a_renderer_without_the_map_work(tmp_path, lacking):
    """The recipe's own lines, run on a stand-in renderer that prints --maps-abi with one word missing, or refuses the
    flag as an older build does. curved-quivers does not stand in for quivers."""
    bash = shutil.which('bash')
    if bash is None:
        pytest.skip('no bash on this machine')
    said = '\\t'.join(['gpuwm-rw-wrfbatch-maps-v1', *(w for w in WORDS if w != lacking)])
    program = tmp_path/'rw_wrfbatch'
    program.write_text('#!/bin/sh\n[ "$1" = --maps-abi ] || exit 2\n' +
                       ('exit 2\n' if lacking == 'the flag itself' else f"printf '{said}\\n'\n"))
    program.chmod(0o755)
    block = recipe().split('# renderer-words\n')[1].split('# end renderer-words\n')[0]
    done = subprocess.run([bash, '-euo', 'pipefail', '-c', 'out=$1 engine=source\n' + block + 'echo built', 'recipe',
                           str(tmp_path)], capture_output=True, text=True)
    if lacking is None:
        assert (done.returncode, done.stdout, done.stderr) == (0, 'built\n', '')
    else:
        first = WORDS[0] if lacking == 'the flag itself' else lacking
        assert done.returncode == 1 and done.stdout == '' and f'lacks {first};' in done.stderr


def test_the_renderer_this_distribution_ships_has_the_map_work():
    from woof.hex import engines
    path, where = engines.locate(engines.RENDERER)
    if path is None or where == "woof's bridge directories":
        pytest.skip(f'no rw_wrfbatch of this distribution (found: {where}); set WOOF_HEX_RW_WRFBATCH to a built one')
    said = subprocess.run([str(path), '--maps-abi'], capture_output=True, text=True, timeout=60).stdout.split()
    assert [word for word in WORDS if word not in said] == []

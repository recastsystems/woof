"""gfs_v17 radiation inputs: the packaged manifest names GFS v17's settings and pins its fix files."""
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / '..' / '..' / 'woof' / 'hex' / 'data' / 'gfs-v17-radiation-inputs.v1.json'


def test_manifest_settings_are_gfs_v17():
    m = json.loads(MANIFEST.read_text())
    s = m['settings']
    assert (s['iaer'], s['ico2'], s['ictm'], s['isol'], s['ialb'], s['iems']) == (1011, 2, 1, 2, 2, 2)
    assert s['frac_grid'] is True and s['volcanic'] is False
    assert m['engine_module'] == 'woof.core.gfs_radiation_inputs:GfsRadiationInputs'


def test_fix_files_are_pinned():
    m = json.loads(MANIFEST.read_text())
    pinned = [f for f in m['fix_files'] if len(f['sha256']) == 64]
    assert {f['name'] for f in pinned} >= {'optics_DU.dat', 'optics_SS.dat', 'optics_SU.dat', 'optics_BC.dat',
                                           'optics_OC.dat', 'co2historicaldata_2024.txt',
                                           'solarconstant_noaa_an.txt'}

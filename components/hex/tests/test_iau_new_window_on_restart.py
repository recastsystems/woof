"""An assimilation cycle restarts and brings a NEW change to lay in slowly. No card.  Put beside hex's own tests and run with pytest
(uses test_public_continuation_defects' made-up payload: window 10 s, steps of 3 s)."""
import json
import numpy as np
import pytest
from test_public_continuation_defects import _iau, _iau_payload


def _another(path, tag):
    m = json.loads((path / 'manifest.json').read_text())
    for row in m['fields']:
        row['unpartitioned_sha256'] = tag + row['name']
    (path / 'manifest.json').write_text(json.dumps(m))


def _saved(path, seconds):
    w = _iau(path); w.position[...] = np.float32(seconds); return w.checkpoint_state()


def test_restart_file_without_a_window(tmp_path):
    _iau_payload(tmp_path)
    w = _iau(tmp_path, checkpoint=None, restart=True)
    assert w.position == 0 and w.expected_fraction() == 0


@pytest.mark.parametrize('seconds', [9.99996, 10, 12, 900])
def test_window_of_the_cycle_before_is_over(tmp_path, seconds):
    # 9.99996 s: a 32-bit sum of steps that ends just short, as 500 steps of 7.2 s do on an hour
    _iau_payload(tmp_path); saved = _saved(tmp_path, seconds); _another(tmp_path, 'new')
    w = _iau(tmp_path, checkpoint=saved, restart=True)
    assert w.position == 0
    from woof.hex.iau_v842 import atm_iau_coef_window
    assert sum(float(atm_iau_coef_window(w.config, t, 3)) * 3 for t in (0, 3, 6, 9, 12)) == pytest.approx(1)


def test_same_change_after_its_window_is_not_laid_in_twice(tmp_path):
    _iau_payload(tmp_path)
    w = _iau(tmp_path, checkpoint=_saved(tmp_path, 12), restart=True)
    assert w.position == 12
    from woof.hex.iau_v842 import atm_iau_coef_window
    assert float(atm_iau_coef_window(w.config, float(w.position), 3)) == 0


def test_another_change_inside_an_open_window_is_still_refused(tmp_path):
    _iau_payload(tmp_path); saved = _saved(tmp_path, 6); _another(tmp_path, 'new')
    with pytest.raises(ValueError, match='increment payload changed'):
        _iau(tmp_path, checkpoint=saved, restart=True)

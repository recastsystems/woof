"""Moving-nest precipitation archives must survive final state hashing.

The archive is serialized restart scratch (``classify_scratch_slot`` returns
``"serialize"`` for every archive slot, cad3e965f5), so the final digest
hashes it through ``restart._scratch_manifest``, exactly once; the lazy
extra manifest leaves it to that road (6b03902cc2) instead of adding it a
second time.
"""
from types import SimpleNamespace
import numpy as np
import pytest
from woof.io import restart as restart_io
from woof.state_digest import _canonical_extra_manifest, canonical_state_digest
from woof.core.nest_accumulation import PREFIX, META
from woof.core.physics_continuation import STRIP_ACCUMULATORS


class _Clock:
    dtbc_fp32 = 12.0


def test_archive_payload_and_origin_are_part_of_manifest(monkeypatch):
    scratch = {PREFIX + name: np.ones((3, 4), dtype='f4') for name in STRIP_ACCUMULATORS}
    scratch[META] = np.array([2, 3, 0, 0], dtype='i8')
    state = SimpleNamespace(_scratch=scratch, elapsed_seconds=0.0, physics=None)
    restart = restart_io._scratch_manifest(state)
    assert set(restart) == {'scratch/' + name for name in scratch}
    assert all(restart['scratch/' + name] is value for name, value in scratch.items())
    assert _canonical_extra_manifest(state) == {}
    monkeypatch.setattr(restart_io, 'state_manifest', lambda state: {})
    digest = canonical_state_digest(state, _Clock())
    assert set(digest['field_order']) == {'scratch/' + name for name in scratch}
    scratch[META][0] += 1
    assert canonical_state_digest(state, _Clock())['sha256'] != digest['sha256']


def test_unregistered_archive_field_is_not_silently_ignored():
    with pytest.raises(RuntimeError, match='not a concrete registered member'):
        _canonical_extra_manifest(SimpleNamespace(_scratch={PREFIX + 'unknown': np.zeros((2, 2))}))

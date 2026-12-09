import numpy as np
import pytest
from woof.hex.torch_bridge.hex import HexEngine, ShadowSpan


class Shadow:
    def __init__(self):
        self.words = {i: np.zeros(64, np.float32) for i in (1, 2)}

    def shadow(self, alloc, offset, nbytes):
        return self.words[alloc][offset // 4:(offset + nbytes) // 4]


def adapter(state=None):
    engine = HexEngine(None, None, ncol=3, nz=2, xp=np,
                       install=lambda *a, **k: None, uninstall=lambda: None,
                       state_allocs=state, slot_fields=("theta", "qv"))
    engine.rev = Shadow()
    return engine


def test_tables_share_allocation_and_have_step_and_base_offsets():
    e = adapter()
    e.table_allocs = {"theta": ShadowSpan(1, 4), "qv": ShadowSpan(1, 80)}
    e.rev.words[1][:] = np.arange(64)
    for k in range(2):
        a = e._slot(k)
        np.testing.assert_array_equal(a["theta"].ravel(), np.arange(1+6*k, 7+6*k))
        np.testing.assert_array_equal(a["qv"].ravel(), np.arange(20+6*k, 26+6*k))


def test_state_scatter_selects_boundary_and_leaves_padding_unchanged():
    e = adapter({"p": lambda k: ShadowSpan(k+1, 8, (2, 4))})
    x = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    for boundary in (1, 0):
        e._k = boundary
        e._shadow_add({"p": x * (boundary + 1)})
    for alloc in (1, 2):
        expected = np.zeros(64, np.float32)
        expected[2:5], expected[6:9] = x[0]*alloc, x[1]*alloc
        np.testing.assert_array_equal(e.rev.words[alloc], expected)


def test_invalid_span_fails_before_writing():
    e = adapter()
    for span in (ShadowSpan(1, 1), ShadowSpan(1, 240), ShadowSpan(1, 0, (2,2))):
        with pytest.raises(ValueError):
            e._field_view(span, (2,3))
    assert not np.any(e.rev.words[1])


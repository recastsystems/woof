"""PrunedSnapshotHbmAdjointEngine's gradient bookkeeping cuts give the words of the passes they leave out: a new gradient
written in one pass (add_grad: 0 + delta) holds the words the zero fill and the add in place give (negative zeros,
zeros, subnormals, ordinary values), a gradient that exists or a part of a buffer is added to as before; a cotangent
taken over as a new gradient (take_over_grad) only where a copy of it would have been one; the pass-through leaves out
0 + x only for the buffer the reverse just before wrote with 0 added (_mark_p0)."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _READY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:   # no driver
    _READY = False
pytestmark = pytest.mark.skipif(not _READY, reason="needs CUDA")


def _engine(D):
    e = object.__new__(D.PrunedSnapshotHbmAdjointEngine)
    e.offload_intermediates = True
    e._grad_by_root = {}
    e._grad_dtype = cp.float32
    e._grad_itemsize = 4
    e._protected_grad_roots = set()
    e._tok = lambda a: a
    return e


def _delta(shape, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(shape).astype(np.float32)
    r = rng.random(shape)
    a[r < 0.1] = -0.0
    a[(r >= 0.1) & (r < 0.2)] = 0.0
    a[(r >= 0.2) & (r < 0.25)] = np.float32(1e-41) * np.sign(a[(r >= 0.2) & (r < 0.25)] + 0.5)
    return cp.asarray(a)


@pytest.mark.parametrize("where", ["whole", "part", "existing"])
def test_a_new_gradient_in_one_pass_holds_the_words_of_the_fill_and_the_add(monkeypatch, where):
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    from woof.hex.ad.compiled.engine import _BufToken
    shape = (59, 2001)
    n = shape[0] * shape[1]
    if where == "part":
        tok = _BufToken(bid=7, elem_off=shape[1], shape=(shape[0] - 1, shape[1]), dtype=np.dtype(np.float32),
                        strides=(shape[1] * 4, 4), root_size=n, size=(shape[0] - 1) * shape[1])
    else:
        tok = _BufToken(bid=7, elem_off=0, shape=shape, dtype=np.dtype(np.float32), strides=(shape[1] * 4, 4),
                        root_size=n, size=n)
    d1, d2 = _delta(tok.shape, 1), _delta(tok.shape, 2)
    out = {}
    for on in ("0", "1"):
        monkeypatch.setenv("WOOF_RDA_DYN_GRAD_ONE_PASS", on)
        e = _engine(D)
        if where == "existing":
            e.add_grad(tok, d2)
        e.add_grad(tok, d1)
        out[on] = e._grad_by_root[7].copy()
    assert out["0"].shape == out["1"].shape == (n,)
    assert bool(cp.all(out["0"].view(cp.uint32) == out["1"].view(cp.uint32)))
    # the fill and add make -0 into 0: so does the one pass
    assert not bool(cp.any(out["1"].view(cp.uint32) == np.uint32(0x80000000)))


@pytest.mark.parametrize("where", ["new", "exists", "part", "layout"])
def test_a_cotangent_is_taken_over_only_where_its_copy_would_be_a_new_gradient(where):
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    from woof.hex.ad.compiled.engine import _BufToken
    shape = (59, 2001)
    n = shape[0] * shape[1]
    tok = _BufToken(bid=3, elem_off=0, shape=shape, dtype=np.dtype(np.float32), strides=(shape[1] * 4, 4),
                    root_size=n, size=n)
    if where == "part":
        tok = _BufToken(bid=3, elem_off=shape[1], shape=(shape[0] - 1, shape[1]), dtype=np.dtype(np.float32),
                        strides=(shape[1] * 4, 4), root_size=n, size=(shape[0] - 1) * shape[1])
    e = _engine(D)
    old = _delta((n,), 4)
    if where == "exists":
        e._grad_by_root[3] = old
    cot = _delta(tok.shape, 5)
    if where == "layout":
        cot = cp.asfortranarray(cot)
    words = cot.copy()
    took = e.take_over_grad(tok, cot)
    assert took == (where == "new")
    if where == "new":
        g = e._grad_by_root[3]
        assert int(g.data.ptr) == int(cot.data.ptr)          # the cotangent itself, -0 kept
        assert bool(cp.all(g.reshape(shape).view(cp.uint32) == words.view(cp.uint32)))
    elif where == "exists":
        assert e._grad_by_root[3] is old
    else:
        assert 3 not in e._grad_by_root


@pytest.mark.parametrize("mark", ["next", "far", "other_buffer", "none"])
def test_the_pass_through_adds_0_unless_the_reverse_just_before_wrote_it_so(monkeypatch, mark):
    """adopt_grad leaves out 0 + x only for the buffer the momentum update's reverse (the operation after it on the
    tape) wrote with 0 added: there it changes no word. Elsewhere -0 becomes 0, as add_grad gives."""
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    from woof.hex.ad.compiled.engine import _BufToken
    monkeypatch.delenv("WOOF_RDA_DYN_EXACT", raising=False)
    shape = (59, 2001)
    n = shape[0] * shape[1]
    tok = _BufToken(bid=5, elem_off=0, shape=shape, dtype=np.dtype(np.float32), strides=(shape[1] * 4, 4),
                    root_size=n, size=n)
    e = _engine(D)
    e._p0_mark = None
    g = _delta(shape, 3)
    words = g.copy()
    if mark != "none":
        e._grad_by_root[5] = g.reshape(-1)
        other = _delta(shape, 6)
        e._grad_by_root[6] = other.reshape(-1)
        e._rev_idx = {"next": 11, "far": 12, "other_buffer": 11}[mark]
        e._mark_p0(tok if mark != "other_buffer" else _BufToken(
            bid=6, elem_off=0, shape=shape, dtype=np.dtype(np.float32), strides=(shape[1] * 4, 4), root_size=n,
            size=n))
        del e._grad_by_root[5]
    e._rev_idx = 10
    e.adopt_grad(tok, g)
    out = e._grad_by_root[5].reshape(shape)
    if mark == "next":
        assert bool(cp.all(out.view(cp.uint32) == words.view(cp.uint32)))     # left as written
    else:
        assert bool(cp.all(out.view(cp.uint32) == (words + np.float32(0)).view(cp.uint32)))
    assert e._p0_mark is None

"""SA-TKE-EDMF, GFS SAS and NSCV borrow one scratch arena per card instead of each holding its own buffer.

THE BREAKAGE THIS PREVENTS (MEASURED 1 Dec 2026, 60 km x1.163842 at 127 levels, tempo_edmf, CuPy pool census by
call site): the three schemes' cached workspaces were all live at once, 4.0 + 3.5 + 0.5 GiB of the 38.6 GiB the
pool held at its peak, although they run one after another on one stream.  Each kernel writes every workspace slot
it reads, so sharing the bytes changes no word (the 6 h history sha256 comparison is the proof at forecast scale).
"""
import pytest

cp = pytest.importorskip("cupy")

from woof.core import column_scratch  # noqa: E402


def test_one_arena_grows_to_the_largest_request_and_hands_out_its_head():
    column_scratch.release()
    a = column_scratch.borrow(1 << 20)
    assert column_scratch.held_bytes() == 1 << 20
    b = column_scratch.borrow(1 << 10)
    assert b.data.ptr == a.data.ptr and b.nbytes == 1 << 10     # reused, not reallocated
    c = column_scratch.borrow(1 << 21)
    assert column_scratch.held_bytes() == 1 << 21 and c.nbytes == 1 << 21
    assert column_scratch.release() == 1 << 21 and column_scratch.held_bytes() == 0


def test_the_three_schemes_borrow_the_same_bytes():
    from woof.core import satmedmf, shcu_nscv
    from woof.core.sas import SasWorkspace
    column_scratch.release()
    ws_sas = SasWorkspace(50, 64).array          # the largest first: the others take its head
    ws_pbl = satmedmf._get_workspace(64, 1000, cp.float64)
    ws_nscv = shcu_nscv._get_workspace(1000)
    assert ws_pbl.data.ptr == ws_sas.data.ptr == ws_nscv.data.ptr
    assert column_scratch.held_bytes() == max(ws_pbl.nbytes, ws_sas.nbytes, ws_nscv.nbytes)
    assert satmedmf._cached_workspace_bytes() == column_scratch.held_bytes()
    assert satmedmf.release_workspace() > 0 and column_scratch.held_bytes() == 0

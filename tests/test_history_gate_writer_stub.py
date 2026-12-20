"""tilestream.test_history's production-dispatch writer carries what __init__ sets.

BREAKAGE PREVENTED.  The history gate builds ``PerDomainWrfoutWriters`` with
``object.__new__`` around its own per-domain writer, because ``__init__`` reads
a prepared case it does not have.  It set four attributes; ``submit`` reads
more, and when 086e4a873b (14 Dec 2026) added ``_episode_by_grid_id`` to
``__init__`` the gate's production-dispatch case stopped on AttributeError.
``tilestream.test_history.dispatch_writers`` now gives the object every
attribute ``__init__`` assigns, read from ``__init__``'s source, and refuses
by name when one is missing.  These hold that on the CPU.
"""
import pytest


class _Run:
    p_lev_diags = 0
    z_lev_diags = 0


def test_the_history_gates_dispatch_writer_has_every_init_attribute(tmp_path):
    from woof.io.wrfout import PerDomainWrfoutWriters
    from tilestream import test_history as th

    names = th.init_attributes(PerDomainWrfoutWriters)
    assert {"_episode_by_grid_id", "_published_paths", "_writers"} <= names
    writers = th.dispatch_writers(PerDomainWrfoutWriters, tmp_path,
                                  th._StubNode(None, _Run()), object())
    assert names <= set(vars(writers))
    assert writers._episode_by_grid_id == {1: 0}


def test_an_attribute_init_adds_and_the_gate_lacks_refuses_by_name(tmp_path, monkeypatch):
    from woof.io.wrfout import PerDomainWrfoutWriters
    from tilestream import test_history as th

    real = th.init_attributes
    monkeypatch.setattr(th, "init_attributes",
                        lambda cls: real(cls) | {"_added_after_this_test"})
    with pytest.raises(AssertionError, match="_added_after_this_test"):
        th.dispatch_writers(PerDomainWrfoutWriters, tmp_path,
                            th._StubNode(None, _Run()), object())

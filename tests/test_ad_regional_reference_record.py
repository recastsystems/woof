"""The finite-difference reference process runs from a source tree as well as from an installed wheel.

Breakage this prevents: ``reference.record_check`` asked importlib.metadata for the woof distribution, which a source
tree on PYTHONPATH does not have, so every reference process of ``woof adjoint-test`` stopped on
PackageNotFoundError there (the four-card machine, 21 Dec 2026) and no finite difference was measured.
"""
import importlib.metadata as md


def test_a_source_tree_has_no_record_and_the_check_says_so(monkeypatch):
    from woof.ad.regional import reference

    def missing(name):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "distribution", missing)
    got = reference.record_check()
    assert got == {"dist": "recast-woof", "version": None, "files_checked": 0, "files_changed": 0, "installed": False}

"""The fast SAMF compiler is required before a door restarts or builds a window."""
from argparse import Namespace
import sys
from types import ModuleType

import pytest

from woof.hex.ad import gfs_v17_door as D


@pytest.fixture
def compiler(monkeypatch):
    name = "woof.ad.samf_nvcc"
    module = ModuleType(name)

    def missing():
        raise RuntimeError("nvcc for the fast SAMF derivative is missing")

    module.require_samf_nvcc = missing
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.mark.parametrize("door", D.DOORS)
def test_missing_nvcc_refused_before_restart(door, compiler, monkeypatch):
    monkeypatch.setenv(D.FAST_AD_ENV, "1")
    monkeypatch.setattr(D, "strict_process", lambda _: pytest.fail("restarted before checking nvcc"))
    with pytest.raises(D.GfsV17DoorError, match=f"{door}.*nvcc.*SAMF"):
        D.run(door, Namespace())


def test_direct_window_refuses_before_mesh_or_build(compiler, monkeypatch):
    monkeypatch.setenv(D.FAST_AD_ENV, "1")
    with pytest.raises(D.GfsV17DoorError, match="adjoint-test.*nvcc.*SAMF"):
        D.Run(Namespace(), "adjoint-test")


def test_default_does_not_probe_nvcc(compiler, monkeypatch):
    monkeypatch.delenv(D.FAST_AD_ENV, raising=False)
    D.refuse_missing_samf_nvcc("tangent")


def test_an_engine_without_the_finder_is_told_to_put_nvcc_on_path(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (19 Dec 2026): the refusal named recast-woof[fast-adjoint], an extra no woof release has."""
    import shutil
    monkeypatch.setenv(D.FAST_AD_ENV, "1")
    monkeypatch.setitem(sys.modules, "woof.ad.samf_nvcc", None)   # the import then fails as on an engine without it
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(D.GfsV17DoorError, match="nvcc on PATH") as refused:
        D.refuse_missing_samf_nvcc("tangent")
    assert "pip install" not in str(refused.value)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvcc")
    D.refuse_missing_samf_nvcc("tangent")

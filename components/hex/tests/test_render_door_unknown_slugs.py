"""A product the installed renderer does not know: named by list_catalog, dropped from a standard set (render_door)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from woof.hex import render_door


def _renderer_saying(monkeypatch, stderr: str, returncode: int = 2):
    def fake(command, *, log_prefix, env=None, **_):
        return subprocess.CompletedProcess(command, returncode, stdout="", stderr=stderr)
    monkeypatch.setattr(render_door, "_run_renderer", fake)


def test_the_catalog_names_the_slug_the_renderer_does_not_know(tmp_path, monkeypatch):
    _renderer_saying(monkeypatch, "usage: rw_wrfbatch ...\nunknown product '600mb_temperature_height_winds'; "
                                  "choose from 'all', 'direct'\n")
    with pytest.raises(render_door.RendererLacksProduct) as lack:
        render_door.list_catalog(Path("rw_wrfbatch"), tmp_path / "f.nc", scratch=tmp_path, heavy=False,
                                 products="2m_temperature_10m_winds,600mb_temperature_height_winds")
    assert lack.value.slug == "600mb_temperature_height_winds"
    assert isinstance(lack.value, render_door.RenderDoorError)


def test_any_other_renderer_failure_still_refuses_with_its_own_words(tmp_path, monkeypatch):
    _renderer_saying(monkeypatch, "f.nc: unreadable wrfout (no such file)\n", returncode=1)
    with pytest.raises(render_door.RenderDoorError) as error:
        render_door.list_catalog(Path("rw_wrfbatch"), tmp_path / "f.nc", scratch=tmp_path, heavy=False,
                                 products="2m_temperature_10m_winds")
    assert not isinstance(error.value, render_door.RendererLacksProduct)
    assert "unreadable wrfout" in str(error.value)

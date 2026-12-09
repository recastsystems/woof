"""A checkpoint seal returns the pool's idle card blocks before the next step (0.7.4 fix: the 180 m LES ran out of
card memory on the first step after its hourly full-state checkpoint)."""
import inspect
import sys
import types

from woof.hex.mpasphys import checkpoint_v842


def test_after_step_releases_after_the_seal():
    source = inspect.getsource(checkpoint_v842)
    assert "release_freed_memory()" + chr(10) + " " * 12 + "release_seal_device_blocks()" in source


def test_the_release_frees_the_default_pool(monkeypatch):
    calls = []
    pool = types.SimpleNamespace(free_all_blocks=lambda: calls.append("free"))
    stream = types.SimpleNamespace(is_capturing=lambda: False)
    fake = types.SimpleNamespace(get_default_memory_pool=lambda: pool,
                                 cuda=types.SimpleNamespace(get_current_stream=lambda: stream))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    checkpoint_v842.release_seal_device_blocks()
    assert calls == ["free"]


def test_no_release_inside_a_capture(monkeypatch):
    calls = []
    pool = types.SimpleNamespace(free_all_blocks=lambda: calls.append("free"))
    stream = types.SimpleNamespace(is_capturing=lambda: True)
    fake = types.SimpleNamespace(get_default_memory_pool=lambda: pool,
                                 cuda=types.SimpleNamespace(get_current_stream=lambda: stream))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    checkpoint_v842.release_seal_device_blocks()
    assert calls == []

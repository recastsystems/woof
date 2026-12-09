"""CPU tier: the TEMPO regional dry-column skip switch (woof.core.tempo_regional_dry).

Breakages these prevent: the switch changing a run that does not set it (the runtime class or its cache key moving
for everyone); a strict run that names the switch running the published path and being reported as the skip; the
subclass's TempoCtx drifting from the one TempoRuntime.step fills (the column kernel of the active columns would see
other flags); the routing creeping into the pinned tempo_runtime.py.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("cupy")

from woof.core import tempo, tempo_regional_dry as dry, tempo_runtime as tr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_switch_unset_is_off_and_needs_fast_numerics():
    assert dry.enabled({}) is False
    assert dry.enabled({"WOOF_TEMPO_REGIONAL_DRY": "0", "GPUWM_FWD_SPEED": "1"}) is False
    assert dry.enabled({"WOOF_TEMPO_REGIONAL_DRY": "1", "GPUWM_FWD_SPEED": "1"}) is True
    with pytest.raises(RuntimeError, match="WOOF_TEMPO_REGIONAL_DRY=1 runs only in fast numerics"):
        dry.enabled({"WOOF_TEMPO_REGIONAL_DRY": "1"})
    with pytest.raises(ValueError, match="WOOF_TEMPO_REGIONAL_DRY must be 1 or 0"):
        dry.enabled({"WOOF_TEMPO_REGIONAL_DRY": "2", "GPUWM_FWD_SPEED": "1"})


def _ctx_lines(fn) -> list[str]:
    return [line.strip() for line in inspect.getsource(fn).splitlines() if re.match(r"\s*ctx\[", line)]


def test_ctx_is_filled_as_the_published_step_fills_it():
    published = _ctx_lines(tr.TempoRuntime.step)
    ours = [line.replace("_tr._CLOSED_FLAG", "_CLOSED_FLAG") for line in _ctx_lines(dry.RegionalDryTempoRuntime.step)]
    assert published and ours == published


def test_active_columns_use_the_published_kernels(tmp_path):
    from woof.core.tempo_fast import kernel_source

    source = inspect.getsource(dry.RegionalDryTempoRuntime.step)
    for name in ("tempo_pack_adapter_perm", "tempo_columns_perm", "tempo_unpack_adapter_direct_perm"):
        assert f'self.module.get_function("{name}")' in source
    published = kernel_source(tr.kernel_dir("v3.2.5"))
    for name in ("tempo_pack_adapter_perm", "tempo_columns_perm", "tempo_unpack_adapter_direct_perm"):
        assert f"void {name}(" in published
    ours = dry.kernel_source(tr.kernel_dir("v3.2.5"))
    assert ours.startswith(published)
    for name in dry.ENTRY_POINTS:
        assert f"void {name}(" in ours and f"void {name}(" not in published


def test_pinned_runtime_file_is_not_touched():
    pins = json.loads((ROOT / "woof/ad/gfs_v17/PINS.json").read_text())

    def find(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "file:core/tempo_runtime.py":
                    yield value
                else:
                    yield from find(value)

    pinned = set(find(pins))
    assert pinned, "PINS.json no longer names core/tempo_runtime.py"
    actual = hashlib.sha256((ROOT / "woof/core/tempo_runtime.py").read_bytes()).hexdigest()
    assert pinned == {actual}


def test_overlap_check():
    def arr(ptr, nbytes):
        return SimpleNamespace(nbytes=nbytes, data=SimpleNamespace(ptr=ptr))

    assert not dry.overlapping([arr(0, 16), arr(16, 16), None, arr(64, 0)])
    assert dry.overlapping([arr(0, 16), arr(8, 16)])


class _Recorder:
    made: list = []

    def __init__(self, **kwargs):
        type(self).made.append((type(self).__name__, kwargs))


def _runtime_with_stubs(monkeypatch, tmp_path, environ):
    import woof.tempo_assets as assets
    import woof.core.tempo_profile as profile

    class Plain(_Recorder):
        pass

    class Dry(_Recorder):
        pass

    _Recorder.made = []
    for key in list(environ):
        monkeypatch.setenv(key, environ[key])
    for key in ("WOOF_TEMPO_REGIONAL_DRY", "GPUWM_FWD_SPEED", "WOOF_TEMPO_BLOB"):
        if key not in environ:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(tr, "TempoRuntime", Plain)
    monkeypatch.setattr(dry, "RegionalDryTempoRuntime", Dry)
    monkeypatch.setattr(assets, "ensure_tempo_tables", lambda: tmp_path)
    monkeypatch.setattr(assets, "tempo_table_root", lambda: tmp_path)
    monkeypatch.setattr(profile, "is_gfs_v17", lambda cfg: False)
    monkeypatch.setattr(tempo, "_RUNTIME", {})
    cfg = SimpleNamespace(tempo_version="v3.2.5", tempo_precision="auto")
    tempo._runtime(cfg, 59)
    return list(tempo._RUNTIME), _Recorder.made


def test_runtime_unchanged_without_the_switch(monkeypatch, tmp_path):
    keys, made = _runtime_with_stubs(monkeypatch, tmp_path, {"GPUWM_FWD_SPEED": "1"})
    assert [m[0] for m in made] == ["Plain"]
    assert keys == [("tables", str(tmp_path), 59, "v3.2.5", False)]


def test_runtime_takes_the_skip_with_the_switch(monkeypatch, tmp_path):
    keys, made = _runtime_with_stubs(monkeypatch, tmp_path,
                                     {"GPUWM_FWD_SPEED": "1", "WOOF_TEMPO_REGIONAL_DRY": "1"})
    assert [m[0] for m in made] == ["Dry"]
    assert keys == [("tables", str(tmp_path), 59, "v3.2.5", False, "regional-dry")]


def test_strict_run_naming_the_switch_is_refused(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="WOOF_TEMPO_REGIONAL_DRY=1 runs only in fast numerics"):
        _runtime_with_stubs(monkeypatch, tmp_path, {"WOOF_TEMPO_REGIONAL_DRY": "1"})

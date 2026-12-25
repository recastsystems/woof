"""TEMPO table verification runs once per process and never takes the lock on a staged root.

Every TEMPO microphysics call enters ``woof.core.tempo._runtime(cfg, nz)``
which previously called ``woof.tempo_assets.ensure_tempo_tables()`` before
checking ``_RUNTIME``.  ``ensure_tempo_tables()`` unconditionally acquired the
cross-process ``fetch-tables`` exclusive lock and SHA-256 hashed all 973.4 MB
of TEMPO lookup tables on every call.  Under multi-rank execution sharing one
table root and lock root, every rank serialized behind that exclusive lock on
every forecast step.

These tests pin the fixed behavior:
1. A pre-staged valid root verifies lock-free on first use, then returns on
   the stat-only signature with zero extra SHA-256 hashes or lock holds.
2. Concurrent processes on a pre-staged valid root take zero exclusive locks
   and finish in parallel.
3. Missing files still acquire the ``fetch-tables`` lock and stage atomically
   from ``source_dir``.
4. Modified or corrupted bytes after initial verification still fall through
   to full verification and raise ``TableAssetError`` without overwrite.
5. ``woof.core.tempo._runtime`` hits ``_RUNTIME`` before calling
   ``ensure_tempo_tables()``, while still honoring monkeypatched custom roots
   and ``WOOF_TEMPO_TABLE_ROOT`` overrides.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from woof import fetch_guard
from woof import table_assets
from woof import tempo_assets
from woof.core.thompson_contract import TableAsset

_REPO = Path(__file__).resolve().parents[1]
_PROCESSES = 8
_STEPS = 200


def _payloads():
    return {
        "ccn_activate.bin": b"ccn activate fixture\n" * 64,
        "freeze_water_data_tempo_v3": b"freeze water fixture\n" * 128,
        "qr_acr_qg_data_tempo_v3": b"qr acr qg fixture\n" * 128,
        "qr_acr_qs_data_tempo_v3": b"qr acr qs fixture\n" * 128,
    }


def _assets(payloads):
    return tuple(
        TableAsset(name, len(data), hashlib.sha256(data).hexdigest())
        for name, data in payloads.items()
    )


@pytest.fixture
def staged(tmp_path, monkeypatch):
    payloads = _payloads()
    root = tmp_path / "tempo-v3"
    root.mkdir()
    for name, data in payloads.items():
        (root / name).write_bytes(data)
    monkeypatch.setattr(tempo_assets, "TEMPO_TABLE_ASSETS", _assets(payloads))
    monkeypatch.setenv(fetch_guard.LOCK_ROOT_ENV, str(tmp_path / "locks"))
    tempo_assets._VERIFIED_ROOTS.clear()
    holds = []
    real_hold = fetch_guard.hold

    def counting_hold(kind, target, **kwargs):
        holds.append(kind)
        return real_hold(kind, target, **kwargs)

    monkeypatch.setattr(fetch_guard, "hold", counting_hold)
    classify_calls = []
    real_classify = tempo_assets.classify_assets

    def counting_classify(r, assets):
        classify_calls.append(Path(r))
        return real_classify(r, assets)

    monkeypatch.setattr(tempo_assets, "classify_assets", counting_classify)
    yield root, payloads, holds, classify_calls
    tempo_assets._VERIFIED_ROOTS.clear()


def test_staged_root_verifies_once_without_lock(staged):
    root, _payloads_, holds, classify_calls = staged
    for _ in range(_STEPS):
        assert tempo_assets.ensure_tempo_tables(root) == root
    assert holds == []
    assert len(classify_calls) == 1


def test_changed_file_re_verifies_and_caches_new_signature(staged):
    root, payloads, holds, classify_calls = staged
    tempo_assets.ensure_tempo_tables(root)
    assert len(classify_calls) == 1
    name = next(iter(payloads))
    replacement = root / (name + ".new")
    replacement.write_bytes(payloads[name])
    os.replace(replacement, root / name)
    assert tempo_assets.ensure_tempo_tables(root) == root
    assert len(classify_calls) == 2
    assert holds == []
    assert tempo_assets.ensure_tempo_tables(root) == root
    assert len(classify_calls) == 2


def test_corrupted_bytes_after_verification_are_refused_without_overwrite(staged):
    root, payloads, holds, _classify_calls = staged
    tempo_assets.ensure_tempo_tables(root)
    target = root / next(iter(payloads))
    bad_bytes = b"Z" * target.stat().st_size
    replacement = root / "bad.tmp"
    replacement.write_bytes(bad_bytes)
    os.replace(replacement, target)
    with pytest.raises(table_assets.TableAssetError, match="without overwrite"):
        tempo_assets.ensure_tempo_tables(root)
    assert target.read_bytes() == bad_bytes
    assert holds == ["fetch-tables"]


def test_missing_files_acquire_lock_and_stage_from_source_dir(tmp_path, monkeypatch):
    payloads = _payloads()
    src = tmp_path / "src"
    src.mkdir()
    for name, data in payloads.items():
        (src / name).write_bytes(data)
    root = tmp_path / "empty-dest"
    monkeypatch.setattr(tempo_assets, "TEMPO_TABLE_ASSETS", _assets(payloads))
    monkeypatch.setenv(fetch_guard.LOCK_ROOT_ENV, str(tmp_path / "locks"))
    tempo_assets._VERIFIED_ROOTS.clear()
    holds = []
    real_hold = fetch_guard.hold

    def counting_hold(kind, target, **kwargs):
        holds.append(kind)
        return real_hold(kind, target, **kwargs)

    monkeypatch.setattr(fetch_guard, "hold", counting_hold)
    try:
        assert tempo_assets.ensure_tempo_tables(root, source_dir=src) == root
        assert "fetch-tables" in holds
        holds_after_stage = len(holds)
        for _ in range(25):
            assert tempo_assets.ensure_tempo_tables(root, source_dir=src) == root
        assert len(holds) == holds_after_stage
    finally:
        tempo_assets._VERIFIED_ROOTS.clear()


def test_tempo_runtime_checks_cache_before_ensure_tempo_tables(tmp_path, monkeypatch):
    import sys as _sys
    import types

    # Provide a minimal cupy stub only if cupy is unavailable on this CPU host.
    injected_cupy = "cupy" not in _sys.modules
    if injected_cupy:
        try:
            import cupy  # noqa: F401
            injected_cupy = False
        except ImportError:
            fake_cp = types.ModuleType("cupy")
            fake_cp.float32 = float
            _sys.modules["cupy"] = fake_cp

    try:
        from woof.core import tempo, tempo_runtime
        monkeypatch.setattr(tempo, "_RUNTIME", {})
        monkeypatch.delenv("WOOF_TEMPO_BLOB", raising=False)
        root_a = tmp_path / "root-a"
        root_b = tmp_path / "root-b"
        monkeypatch.setenv(tempo_assets.TEMPO_TABLE_ROOT_ENV, str(root_a))

        ensure_calls = []

        def fake_ensure(root=None, *, source_dir=None):
            resolved = Path(root) if root is not None else tempo_assets.tempo_table_root()
            ensure_calls.append(resolved)
            return resolved

        created = []

        class FakeRuntime:
            def __init__(self, blob_path=None, *, table_dir=None, nz_max=None,
                         max_work_bytes=None, version=None, precision=None):
                self.table_dir = table_dir
                self.nz_max = nz_max
                self.version = version
                created.append((str(table_dir), nz_max, version))

        monkeypatch.setattr(tempo_assets, "ensure_tempo_tables", fake_ensure)
        monkeypatch.setattr(tempo_runtime, "TempoRuntime", FakeRuntime)

        cfg = SimpleNamespace(tempo_version="v3.2.5")
        rt1 = tempo._runtime(cfg, 127)
        for _ in range(50):
            assert tempo._runtime(cfg, 127) is rt1
        assert ensure_calls == [root_a]
        assert created == [(str(root_a), 127, "v3.2.5")]

        # Changing WOOF_TEMPO_TABLE_ROOT misses the default key and resolves the new root.
        monkeypatch.setenv(tempo_assets.TEMPO_TABLE_ROOT_ENV, str(root_b))
        rt2 = tempo._runtime(cfg, 127)
        assert rt2 is not rt1
        assert tempo._runtime(cfg, 127) is rt2
        assert ensure_calls == [root_a, root_b]
        assert created == [(str(root_a), 127, "v3.2.5"), (str(root_b), 127, "v3.2.5")]

        # Monkeypatching ensure_tempo_tables to return a custom path still works.
        custom = tmp_path / "custom-override"
        monkeypatch.setattr(tempo, "_RUNTIME", {})
        monkeypatch.setattr(tempo_assets, "ensure_tempo_tables", lambda *a, **k: custom)
        rt3 = tempo._runtime(cfg, 65)
        assert rt3.table_dir == custom
    finally:
        if injected_cupy:
            _sys.modules.pop("cupy", None)


_CHILD = textwrap.dedent('''
    import base64, hashlib, json, os, sys, time
    from pathlib import Path

    from woof import fetch_guard
    from woof import tempo_assets
    from woof.core.thompson_contract import TableAsset

    steps, go = int(sys.argv[1]), Path(sys.argv[2])
    payloads = {k: base64.b64decode(v) for k, v in json.loads(os.environ["TEMPO_LOCK_TEST_PAYLOADS"]).items()}
    tempo_assets.TEMPO_TABLE_ASSETS = tuple(
        TableAsset(name, len(data), hashlib.sha256(data).hexdigest())
        for name, data in payloads.items()
    )
    holds = []
    real_hold = fetch_guard.hold

    def counting_hold(kind, target, **kwargs):
        holds.append(kind)
        return real_hold(kind, target, **kwargs)

    fetch_guard.hold = counting_hold
    deadline = time.monotonic() + 120
    while not go.exists():
        if time.monotonic() > deadline:
            raise SystemExit("start barrier never opened")
        time.sleep(0.005)
    started = time.monotonic()
    for _ in range(steps):
        tempo_assets.ensure_tempo_tables()
    print(json.dumps({
        "holds": len(holds),
        "seconds": time.monotonic() - started,
    }))
''')


def test_concurrent_processes_on_staged_root_take_zero_locks(tmp_path):
    import base64

    payloads = _payloads()
    root = tmp_path / "home" / ".woof" / "tables" / "tempo-v3"
    root.mkdir(parents=True)
    for name, data in payloads.items():
        (root / name).write_bytes(data)
    shared_tmp = tmp_path / "tmp"
    shared_tmp.mkdir()
    script = tmp_path / "tempo_lock_child.py"
    script.write_text(_CHILD, encoding="utf-8")
    go = tmp_path / "go"
    env = dict(os.environ)
    env.update({
        "TEMPO_LOCK_TEST_PAYLOADS": json.dumps(
            {k: base64.b64encode(v).decode("ascii") for k, v in payloads.items()}
        ),
        "HOME": str(tmp_path / "home"),
        "TMPDIR": str(shared_tmp),
        fetch_guard.LOCK_ROOT_ENV: str(shared_tmp / "woof" / "locks"),
        tempo_assets.TEMPO_TABLE_ROOT_ENV: str(root),
        "PYTHONPATH": os.pathsep.join(
            [str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        ),
    })
    children = [
        subprocess.Popen(
            [sys.executable, str(script), str(_STEPS), str(go)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for _ in range(_PROCESSES)
    ]
    time.sleep(0.5)
    go.write_text("go")
    results = []
    for child in children:
        out, err = child.communicate(timeout=120)
        assert child.returncode == 0, err[-4000:]
        results.append(json.loads(out.strip().splitlines()[-1]))
    assert [r["holds"] for r in results] == [0] * _PROCESSES


@pytest.mark.parametrize("left", [0, 100])
def test_a_table_cut_short_in_the_users_own_folder_is_fetched_again(staged, tmp_path, monkeypatch, capsys, left):
    """THE BREAKAGE: empty TEMPO tables were refused at every start until somebody deleted them by hand."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    root = tmp_path / "home/.woof/tables/tempo-v3"
    root.parent.mkdir(parents=True)
    (tmp_path / "tempo-v3").rename(root)
    source = tmp_path / "source"
    source.mkdir()
    for name, data in _payloads().items():
        (source / name).write_bytes(data)
    cut, other = root / "qr_acr_qg_data_tempo_v3", tmp_path / "other-name"
    cut.write_bytes(_payloads()[cut.name][:left])
    os.link(cut, other)
    assert tempo_assets.ensure_tempo_tables(source_dir=source) == root
    assert cut.read_bytes() == _payloads()[cut.name]
    assert other.stat().st_size == left, "the bytes behind another name of the file were written over"
    assert f"is cut short ({left} of" in capsys.readouterr().err


@pytest.mark.parametrize("data", [b"", b"x"])
def test_a_named_folder_and_a_full_size_table_with_other_bytes_are_refused(staged, tmp_path, data):
    changed = tmp_path / "tempo-v3" / "qr_acr_qg_data_tempo_v3"
    data = data * len(_payloads()[changed.name])
    changed.write_bytes(data)
    with pytest.raises(table_assets.TableAssetError, match="refusing without overwrite"):
        tempo_assets.ensure_tempo_tables(tmp_path / "tempo-v3")
    assert changed.read_bytes() == data


def test_a_hail_table_whose_copy_stops_half_way_leaves_no_file(tmp_path, monkeypatch):
    from woof import thompson_density_tables as hail

    def no_link(source, target):
        raise OSError("another disk")

    def half(source, target):
        Path(target).write_bytes(b"half")
        raise OSError("no space left on device")
    monkeypatch.setattr(hail.os, "link", no_link)
    monkeypatch.setattr(hail.shutil, "copyfile", half)
    (tmp_path / "source").write_bytes(b"whole table")
    with pytest.raises(OSError, match="no space"):
        hail._link_or_copy(tmp_path / "source", tmp_path / "table")
    assert [path.name for path in tmp_path.iterdir()] == ["source"]

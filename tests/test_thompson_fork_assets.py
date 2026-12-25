"""Fork asset acquisition: complete-source pins, atomic writes and real HTTP."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.server
import json
from pathlib import Path
import threading

import pytest

from woof.core.thompson_contract import TableAsset
from woof import table_assets
from woof import thompson_fork_assets as fork


@pytest.fixture
def transfers(tmp_path, monkeypatch):
    # Small transport fixtures exercise acquisition, not scientific coefficients.
    payloads = {f"part-{i}.dat": (f"pinned transfer {i}\n" * 16).encode() for i in range(4)}
    assets = tuple(TableAsset(name, len(data), hashlib.sha256(data).hexdigest())
                   for name, data in payloads.items())
    source = tmp_path / "source"
    source.mkdir()
    for name, data in payloads.items():
        (source / name).write_bytes(data)
    monkeypatch.setattr(fork, "FORK_TABLE_ASSETS", assets)
    monkeypatch.setattr(fork, "_packaged_source", lambda: None)
    monkeypatch.delenv(fork.FORK_TABLE_SOURCE_ROOT_ENV, raising=False)
    monkeypatch.delenv(fork.FORK_TABLE_ASSET_URL_BASE_ENV, raising=False)
    def unavailable(*args):
        raise FileNotFoundError("test prerequisite is unavailable")
    monkeypatch.setattr(fork, "_build_source", unavailable)
    monkeypatch.setattr(fork, "_make_on_card", lambda *a: "off in this test")
    # The published release route is off unless a test serves it.
    monkeypatch.setenv(fork.FORK_RELEASE_BASE_ENV, "")
    fork._VERIFIED_ROOTS.clear()
    return source, tmp_path / "cache", payloads


def test_complete_local_source_is_pinned_then_reused_without_copy(transfers, monkeypatch):
    source, root, payloads = transfers
    monkeypatch.setenv(fork.FORK_TABLE_SOURCE_ROOT_ENV, str(source))
    assert fork.ensure_thompson_fork_tables(root) == root
    receipt = json.loads((root / "fork-table-acquisition.json").read_text())
    assert receipt["table_set"] == fork.FORK_TABLE_SET_ID
    assert receipt["acquired_from"] == str(source)
    before = {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in root.iterdir()}
    monkeypatch.setattr(fork, "fetch_asset_from_dir", lambda *a: pytest.fail("valid cache recopied"))
    assert fork.ensure_thompson_fork_tables(root) == root
    assert before == {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in root.iterdir()}
    assert {name: (root / name).read_bytes() for name in payloads} == payloads


@pytest.mark.parametrize("change", ["missing", "size", "hash"])
def test_bad_source_cannot_publish_any_file(transfers, change):
    source, root, payloads = transfers
    path = source / next(iter(payloads))
    if change == "missing":
        path.unlink()
    elif change == "size":
        path.write_bytes(b"short")
    else:
        path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(table_assets.TableAssetError, match="not the canonical complete set"):
        fork.ensure_thompson_fork_tables(root, source_dir=source)
    assert not list(root.glob("*.dat"))


def test_wrong_cache_is_preserved_and_not_replaced(transfers):
    source, root, payloads = transfers
    fork.ensure_thompson_fork_tables(root, source_dir=source)
    bad = root / next(iter(payloads))
    bad.write_bytes(b"x" * bad.stat().st_size)
    with pytest.raises(table_assets.TableAssetError, match="without overwrite"):
        fork.ensure_thompson_fork_tables(root, source_dir=source)
    assert bad.read_bytes() == b"x" * bad.stat().st_size
    assert not list(root.glob(".*fetch-partial*"))


def _range(header, size):
    """``(first, last)`` of a single ``bytes=a-b`` request, else None."""
    if not header or not header.startswith("bytes="):
        return None
    first, _, last = header[len("bytes="):].partition("-")
    first = int(first)
    last = min(int(last), size - 1) if last else size - 1
    return first, last


def _answer(handler, payload, *, truncate_to=None):
    """Answer like a release host: ranges get 206 with Content-Range.

    The pinned table fetch reads the object length from a one-byte range
    before it transfers (rw_fetch), as GitHub release assets, Hugging Face
    and NCAR all answer. ``truncate_to`` sends a full length header and
    then fewer bytes, a connection that drops mid-body.
    """
    span = _range(handler.headers.get("Range"), len(payload))
    body = payload if span is None else payload[span[0]:span[1] + 1]
    handler.send_response(200 if span is None else 206)
    if span is not None:
        handler.send_header("Content-Range", f"bytes {span[0]}-{span[1]}/{len(payload)}")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(body if truncate_to is None else body[:truncate_to])
    handler.close_connection = True
    return span


class _Server:
    def __init__(self, payloads, *, short_first=False):
        self.counts = {}
        self.short_first = short_first
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                name = self.path.rsplit("/", 1)[-1]
                payload = payloads[name]
                span = _range(self.headers.get("Range"), len(payload))
                if span == (0, 0):
                    _answer(self, payload)      # the length probe moves no file
                    return
                parent.counts[name] = parent.counts.get(name, 0) + 1
                # While short_first is set every transfer drops after 5
                # bytes, so a client retry cannot paper over it.
                _answer(self, payload, truncate_to=5 if parent.short_first else None)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:" + str(self.httpd.server_address[1])

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()


def test_concurrent_cache_misses_fetch_each_verified_file_once(transfers, monkeypatch):
    source, root, payloads = transfers
    server = _Server(payloads)
    monkeypatch.setenv(fork.FORK_TABLE_ASSET_URL_BASE_ENV, server.url)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: fork.ensure_thompson_fork_tables(root), range(2)))
        assert results == [root, root]
        assert server.counts == {name: 1 for name in payloads}
        assert {name: (root / name).read_bytes() for name in payloads} == payloads
        assert not list(root.glob(".*fetch-partial*"))
    finally:
        server.close()


def test_truncated_download_cannot_land_and_fresh_attempt_recovers(transfers, monkeypatch):
    source, root, payloads = transfers
    server = _Server(payloads, short_first=True)
    monkeypatch.setenv(fork.FORK_TABLE_ASSET_URL_BASE_ENV, server.url)
    try:
        with pytest.raises(table_assets.TableAssetError):
            fork.ensure_thompson_fork_tables(root)
        assert not list(root.glob("*.dat"))
        assert not list(root.glob(".*fetch-partial*"))
        server.short_first = False
        assert fork.ensure_thompson_fork_tables(root) == root
        assert {name: (root / name).read_bytes() for name in payloads} == payloads
    finally:
        server.close()


def test_a_named_bad_source_does_not_fall_through_to_a_mirror(transfers, monkeypatch):
    source, root, payloads = transfers
    monkeypatch.setenv(fork.FORK_TABLE_SOURCE_ROOT_ENV, str(source / "wrong"))
    monkeypatch.setenv(fork.FORK_TABLE_ASSET_URL_BASE_ENV, "http://127.0.0.1:1")
    monkeypatch.setattr(fork, "fetch_asset_from_url", lambda *a: pytest.fail("named source ignored"))
    with pytest.raises(table_assets.TableAssetError, match="not the canonical complete set"):
        fork.ensure_thompson_fork_tables(root)


def test_unavailable_canonical_source_names_the_real_offline_command(transfers):
    _source, root, _payloads = transfers
    with pytest.raises(FileNotFoundError, match="--thompson-fork-only --from DIR"):
        fork.ensure_thompson_fork_tables(root)
    assert not list(root.glob("*.dat"))
    assert not list(root.glob(".fork-build-*"))


def test_fork_cli_only_uses_the_same_transaction_and_leaves_classic_alone(transfers, monkeypatch):
    source, root, payloads = transfers
    monkeypatch.setattr(table_assets, "stage_classic_tables", lambda *a: pytest.fail("classic touched"))
    args = argparse.Namespace(thompson_fork=True, thompson_fork_only=True,
                              from_dir=str(source), thompson_fork_root=str(root))
    assert table_assets.fetch_tables_main(args) == 0
    assert {name: (root / name).read_bytes() for name in payloads} == payloads


def test_runtime_root_acquires_the_selected_fork_set(transfers, monkeypatch):
    source, root, payloads = transfers
    monkeypatch.setenv("WOOF_THOMPSON_FORK_TABLE_ROOT", str(root))
    monkeypatch.setenv(fork.FORK_TABLE_SOURCE_ROOT_ENV, str(source))
    from woof.core.microphysics_aerosol import _wrf39_table_root
    assert _wrf39_table_root() == str(root)
    assert {name: (root / name).read_bytes() for name in payloads} == payloads


def test_fresh_cache_invokes_the_default_source_builder(transfers, monkeypatch):
    source, root, payloads = transfers
    calls = []
    def build(work, log):
        calls.append(work)
        work.mkdir(parents=True)
        (work / "source-build-receipt.json").write_text('{"test": "small transport fixture"}')
        return source
    monkeypatch.setattr(fork, "_build_source", build)
    assert fork.ensure_thompson_fork_tables(root) == root
    assert len(calls) == 1
    assert json.loads((root / "fork-table-acquisition.json").read_text())["acquired_from"] == "pinned-public-source-build"
    assert {name: (root / name).read_bytes() for name in payloads} == payloads


def test_standalone_staging_ships_the_exact_small_generation_harness(tmp_path, monkeypatch):
    import tomllib
    from tools import build_rw_wps_release as release
    from woof.thompson_fork_build import HARNESS_PINS
    # A lane can validate its uncommitted additions before the coordinator
    # commits. This only removes the Git tracking precondition, not the copy
    # or staged-import checks used by the actual standalone builder.
    monkeypatch.setattr(release, "_require_tracked", lambda path: None)
    stage = tmp_path / "standalone"
    report = release._stage_rw_wps_python_project(stage)
    package_data = tomllib.loads((stage / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["woof"]
    assert "data/thompson/fork-build/*.F90" in package_data
    for name, digest in HARNESS_PINS.items():
        relative = "woof/data/thompson/fork-build/" + name
        assert relative in report["files"]
        assert hashlib.sha256((stage / relative).read_bytes()).hexdigest() == digest
    assert not any(name.endswith(("freezeH2O.dat", "qr_acr_qg.dat", "qr_acr_qs.dat")) for name in report["files"])


def _published_server(directory, prefix):
    """A real HTTP server publishing ``directory``'s files under ``prefix``,
    answering byte ranges as a release host does."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.lstrip("/")
            path = directory / name[len(prefix):] if name.startswith(prefix) else None
            if path is None or not path.is_file():
                self.send_error(404)
                return
            _answer(self, path.read_bytes())

        def log_message(self, *args):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_published_release_reaches_a_machine_without_fortran(transfers, monkeypatch):
    """No named source, no mirror, no compiler: the pinned set arrives from
    the published release under its prefixed names, verified, and the
    source build is never attempted."""
    source, root, payloads = transfers
    server, url = _published_server(source, fork.FORK_PUBLISHED_PREFIX)
    try:
        monkeypatch.setenv(fork.FORK_RELEASE_BASE_ENV, url)
        monkeypatch.setattr(fork, "_build_source",
                            lambda *a: pytest.fail("build attempted"))
        assert fork.ensure_thompson_fork_tables(root) == root
    finally:
        server.shutdown()
    assert {name: (root / name).read_bytes() for name in payloads} == payloads
    receipt = json.loads((root / "fork-table-acquisition.json").read_text())
    assert receipt["acquired_from"] == url
    assert {a["published_as"] for a in receipt["assets"]} == {
        fork.FORK_PUBLISHED_PREFIX + name for name in payloads}


def test_an_unpublished_release_falls_back_to_the_source_build(transfers, monkeypatch):
    source, root, payloads = transfers
    empty = root.parent / "empty"
    empty.mkdir()
    server, url = _published_server(empty, fork.FORK_PUBLISHED_PREFIX)
    calls = []

    def build(work, log):
        calls.append(work)
        work.mkdir(parents=True)
        (work / "source-build-receipt.json").write_text('{"test": "fallback"}')
        return source
    try:
        monkeypatch.setenv(fork.FORK_RELEASE_BASE_ENV, url)
        monkeypatch.setattr(fork, "_build_source", build)
        assert fork.ensure_thompson_fork_tables(root) == root
    finally:
        server.shutdown()
    assert len(calls) == 1
    assert {name: (root / name).read_bytes() for name in payloads} == payloads


def test_wrong_published_bytes_never_land(transfers, monkeypatch):
    source, root, payloads = transfers
    wrong = root.parent / "wrong"
    wrong.mkdir()
    for name, data in payloads.items():
        (wrong / name).write_bytes(data[:-1] + b"X")
    server, url = _published_server(wrong, fork.FORK_PUBLISHED_PREFIX)
    try:
        monkeypatch.setenv(fork.FORK_RELEASE_BASE_ENV, url)
        with pytest.raises(FileNotFoundError, match="published release"):
            fork.ensure_thompson_fork_tables(root)
    finally:
        server.shutdown()
    assert not list(root.glob("*.dat"))


@pytest.mark.parametrize("version,tags", [
    ("1.1.2", ("v1.1.2", "v1.1.0")),
    ("1.1.0", ("v1.1.0",)),
    ("1.0.3", ("v1.1.0",)),
    ("1.2.0.dev3", ("v1.1.0",)),
])
def test_the_default_published_bases_are_this_release_then_the_first_carrier(monkeypatch, version, tags):
    """The cut uploads the set to every release from 2.8.7 on
    (tools/release/cut/fork_tables.py), so a wheel asks its own release
    first.  The breakage: the set pointed at the classic table release
    (v1.0.0), which never carried it, so every wheel fell through to a
    local Fortran build."""
    import woof
    from woof.table_assets import RELEASE_ASSET_BASE_URL
    monkeypatch.delenv(fork.FORK_RELEASE_BASE_ENV, raising=False)
    monkeypatch.setattr(woof, "__version__", version)
    root = RELEASE_ASSET_BASE_URL.rsplit("/", 1)[0]
    assert root == "https://github.com/recastsystems/woof/releases/download"
    assert fork._published_bases() == tuple(f"{root}/{tag}" for tag in tags)


def test_the_release_base_override_names_one_host_or_turns_the_route_off(monkeypatch):
    monkeypatch.setenv(fork.FORK_RELEASE_BASE_ENV, "http://mirror.example/fork/")
    assert fork._published_bases() == ("http://mirror.example/fork",)
    monkeypatch.setenv(fork.FORK_RELEASE_BASE_ENV, " ")
    assert fork._published_bases() == ()


def test_an_unpublished_own_release_falls_through_to_the_first_carrier(transfers, monkeypatch):
    """A checkout ahead of the last release (its own tag not published yet)
    still downloads the pinned set instead of building it."""
    source, root, payloads = transfers
    empty = root.parent / "empty"
    empty.mkdir()
    absent, absent_url = _published_server(empty, fork.FORK_PUBLISHED_PREFIX)
    carrier, carrier_url = _published_server(source, fork.FORK_PUBLISHED_PREFIX)
    try:
        monkeypatch.setattr(fork, "_published_bases", lambda: (absent_url, carrier_url))
        monkeypatch.setattr(fork, "_build_source", lambda *a: pytest.fail("build attempted"))
        assert fork.ensure_thompson_fork_tables(root) == root
    finally:
        absent.shutdown()
        carrier.shutdown()
    assert {name: (root / name).read_bytes() for name in payloads} == payloads
    assert json.loads((root / "fork-table-acquisition.json").read_text())["acquired_from"] == carrier_url


def test_fetch_tables_stages_the_set_where_the_loader_reads_it(transfers, monkeypatch, capsys):
    """`woof fetch-tables --thompson-fork` with no root downloads into the
    loader's default root, and the loader then resolves that copy with no
    network and no environment variable."""
    from woof import physics_compat
    source, _root, payloads = transfers
    home = _root.parent / "home"
    monkeypatch.delenv(physics_compat.THOMPSON_FORK_TABLE_ROOT_ENV, raising=False)
    monkeypatch.setattr(physics_compat, "user_thompson_table_root",
                        lambda: home / ".woof" / "tables" / "thompson")
    server, url = _published_server(source, fork.FORK_PUBLISHED_PREFIX)
    try:
        monkeypatch.setenv(fork.FORK_RELEASE_BASE_ENV, url)
        monkeypatch.setattr(table_assets, "stage_classic_tables", lambda *a: pytest.fail("classic touched"))
        args = argparse.Namespace(thompson_fork=True, thompson_fork_only=True,
                                  from_dir=None, thompson_fork_root=None)
        assert table_assets.fetch_tables_main(args) == 0
    finally:
        server.shutdown()
    staged = home / ".woof" / "tables" / "thompson-wrf39-noaa"
    assert Path(physics_compat.thompson_fork_table_root()) == staged
    assert {name: (staged / name).read_bytes() for name in payloads} == payloads
    assert "verified" in capsys.readouterr().out
    fork._VERIFIED_ROOTS.clear()
    monkeypatch.setenv(fork.FORK_RELEASE_BASE_ENV, "http://127.0.0.1:1")
    monkeypatch.setattr(fork, "fetch_asset_from_url", lambda *a, **k: pytest.fail("network touched"))
    from woof.core.microphysics_aerosol import _wrf39_table_root
    assert Path(_wrf39_table_root()) == staged


def test_a_byte_different_staged_table_is_a_named_refusal(transfers, monkeypatch, capsys):
    """The CLI and the runtime both refuse a staged file with other bytes,
    and neither overwrites it."""
    source, root, payloads = transfers
    assert fork.ensure_thompson_fork_tables(root, source_dir=source) == root
    bad = root / next(iter(payloads))
    bad.write_bytes(b"y" * bad.stat().st_size)
    fork._VERIFIED_ROOTS.clear()
    assert fork.stage_thompson_fork_tables(source_dir=source, root=root) == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out and "different bytes" in out and bad.name in out
    monkeypatch.setenv("WOOF_THOMPSON_FORK_TABLE_ROOT", str(root))
    from woof.core.microphysics_aerosol import _wrf39_table_root
    with pytest.raises(table_assets.TableAssetError, match="without overwrite"):
        _wrf39_table_root()
    assert bad.read_bytes() == b"y" * bad.stat().st_size


def test_plain_fetch_tables_acquires_no_fork_tables(monkeypatch):
    """A run or a setup that does not select the fork generation acquires
    no dependency on its tables: the default command never enters the fork
    leg."""
    monkeypatch.setattr(fork, "stage_thompson_fork_tables", lambda *a, **k: pytest.fail("fork leg entered"))
    monkeypatch.setattr(fork, "ensure_thompson_fork_tables", lambda *a, **k: pytest.fail("fork acquired"))
    monkeypatch.setattr(table_assets, "stage_classic_tables", lambda args: 0)
    assert table_assets.fetch_tables_main(argparse.Namespace(from_dir=None)) == 0


def test_only_the_fork_generation_reaches_the_fork_tables():
    """The runtime acquires the fork set from one place, and only under the
    fork generation: `_wrf39_table_root()` is called only by the two mode-specific
    adapter (`_apply_thompson_fork_call`, which the mp=28 call reaches only
    for thompson_version = "wrf_39_noaa"), and `ensure_thompson_fork_tables`
    has no other caller."""
    import ast
    repo = Path(__file__).resolve().parents[1]
    callers = {}
    for path in (repo / "woof").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        names = [name for name in ("ensure_thompson_fork_tables", "_wrf39_table_root") if name in text]
        if not names:
            continue
        for node in ast.walk(ast.parse(text)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in names):
                callers.setdefault(node.func.id, []).append(path.relative_to(repo).as_posix())
    assert sorted(callers["ensure_thompson_fork_tables"]) == [
        "woof/core/microphysics_aerosol.py", "woof/thompson_fork_assets.py"]
    assert callers["_wrf39_table_root"] == ["woof/core/microphysics_aerosol.py"] * 2
    tree = ast.parse((repo / "woof/core/microphysics_aerosol.py").read_text(encoding="utf-8"))
    owners = [node.name for node in ast.walk(tree)
              if isinstance(node, ast.FunctionDef)
              and any(isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)
                      and inner.func.id == "_wrf39_table_root"
                      for inner in ast.walk(node))]
    assert owners == ["_apply_thompson_fork_call", "_apply_thompson_aerosol_call"]
    owner = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "_apply_thompson_aerosol_call")
    branch = next(n for n in ast.walk(owner) if isinstance(n, ast.If)
                  and isinstance(n.test, ast.Name) and n.test.id == "wrf39")
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == "_wrf39_table_root"
               for stmt in branch.body for n in ast.walk(stmt))
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "_wrf39_table_root"
                   for stmt in branch.orelse for n in ast.walk(stmt))
    assert any(isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "wrf39" for t in n.targets)
               and ast.unparse(n.value) == "version == 'wrf_39_noaa'"
               for n in owner.body)
    # Each mode has one acquisition. The strict route returns before the
    # retained default adapter reaches its guarded acquisition.
    acquisitions = [n for n in ast.walk(tree)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == "_wrf39_table_root"]
    assert len(acquisitions) == 2
    strict_branch = next(n for n in owner.body if isinstance(n, ast.If)
                         and ast.unparse(n.test) == "ENABLED and version == 'wrf_39_noaa'")
    assert len(strict_branch.body) == 1
    ret = strict_branch.body[0]
    assert isinstance(ret, ast.Return)
    assert isinstance(ret.value, ast.Call)
    assert ret.value.func.id == "_apply_thompson_fork_call"

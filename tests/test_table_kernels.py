"""The Thompson tables made on the card are the pinned files, and they come before a download or a Fortran build.

What this closes: a first 3 km run downloaded 346 MB of HRRR tables, and mp_physics = 38 compiled WRF's
Fortran and integrated a 675 MB table on the user's processor for up to three quarters of an hour (3.0.19).
"""
from __future__ import annotations

import hashlib
import struct

import pytest

from woof import table_kernels
from woof import thompson_density_tables as hail
from woof import thompson_fork_assets as fork
from woof.core.thompson_contract import TableAsset, TableRecord


def _card():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no card")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"no card: {error}")


@pytest.mark.gpu
@pytest.mark.parametrize("name, assets", [("wrf_39_noaa", fork.FORK_TABLE_ASSETS),
                                          ("wrf_461_hail", hail.HAIL_TABLE_ASSETS)])
def test_the_card_writes_the_pinned_bytes(tmp_path, name, assets):
    _card()
    import time
    start = time.perf_counter()
    assert table_kernels.build_in_child(name, tmp_path) is None
    print(f"{name}: {time.perf_counter() - start:.1f} s")
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(asset.filename for asset in assets)
    for asset in assets:
        with (tmp_path / asset.filename).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == asset.sha256, asset.filename


def test_the_kernels_compile_for_a_card():
    """Both sets compile in NVRTC, so a machine without a card still checks the source."""
    pytest.importorskip("cupy.cuda.compiler")
    from cupy.cuda import nvrtc
    try:
        nvrtc.getVersion()
    except Exception as error:  # noqa: BLE001 - a machine without NVRTC
        pytest.skip(f"no NVRTC here: {error}")
    from woof.nvrtc_cache_key import compile_program
    for switch, _axis, _densities in table_kernels.SETS.values():
        # through the keyed helper (A160): one program name under two switches
        compile_program(table_kernels.source(), (*table_kernels.OPTIONS, f"-D{switch}=1", "-arch=compute_80"),
                        name="tables.cu")


def test_a_record_file_is_wrf_sequential(tmp_path):
    import numpy as np
    target = table_kernels._File(tmp_path / "t.dat", (TableRecord("a", (2, 3)), TableRecord("b", (2, 2))))
    target.put(0, 0, np.arange(6.0).reshape(1, 6))
    target.put(1, 0, np.full((1, 4), 7.0))
    target.close()
    assert (tmp_path / "t.dat").read_bytes() == (
        struct.pack("<i6di", 48, *range(6), 48) + struct.pack("<i4di", 32, 7, 7, 7, 7, 32))


@pytest.mark.parametrize("module, pins, ensure", [(fork, "FORK_TABLE_ASSETS", "ensure_thompson_fork_tables"),
                                                  (hail, "HAIL_TABLE_ASSETS", "ensure_thompson_hail_tables")])
def test_the_card_comes_first_and_wrong_bytes_never_land(tmp_path, monkeypatch, module, pins, ensure):
    data = b"pinned table"
    asset = TableAsset("table.dat", len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(module, pins, (asset,))
    monkeypatch.setattr(fork, "_packaged_source", lambda: None)
    for name in (fork.FORK_TABLE_SOURCE_ROOT_ENV, fork.FORK_TABLE_ASSET_URL_BASE_ENV,
                 hail.HAIL_TABLE_SOURCE_ROOT_ENV):
        monkeypatch.delenv(name, raising=False)
    older = []

    def other_way(*args, **kwargs):
        older.append(args)
        raise FileNotFoundError("the older way")
    monkeypatch.setattr(fork, "_fetch_published", other_way)
    monkeypatch.setattr(fork, "_build_source", other_way)
    monkeypatch.setattr(hail, "build_hail_table", other_way)

    def make(content):
        def build(name, folder):
            folder.mkdir()
            (folder / asset.filename).write_bytes(content)
        return build
    monkeypatch.setattr(table_kernels, "build_in_child", make(data))
    root = tmp_path / "good"
    assert getattr(module, ensure)(root) == root
    assert (root / asset.filename).read_bytes() == data and not older
    monkeypatch.setattr(table_kernels, "build_in_child", make(b"another tabl"))
    with pytest.raises(FileNotFoundError, match="the older way"):
        getattr(module, ensure)(tmp_path / "bad")
    assert older and not (tmp_path / "bad" / asset.filename).exists()
    assert not list((tmp_path / "bad").glob(".card-build-*"))

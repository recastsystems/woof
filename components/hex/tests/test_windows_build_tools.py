# SPDX-License-Identifier: Apache-2.0
"""tools/build_windows_wheel.py and tools/windows_source_fixes.py: the Windows wheel is the Linux one with Windows
programs, and the Windows build's copy of a pinned engine revision reads a file range on Windows too."""
from __future__ import annotations

import base64
import hashlib
import sys
import zipfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import build_windows_wheel  # noqa: E402
import windows_source_fixes  # noqa: E402

ELF, MZ = b"\x7fELF" + bytes(60), b"MZ" + bytes(62)


def _linux_wheel(folder: Path, programs: dict[str, bytes]) -> Path:
    wheel = folder / "gpuwm_hex-9.9.9-py3-none-manylinux_2_28_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as made:
        made.writestr("woof/hex/__init__.py", "x = 1\n")
        for name, data in programs.items():
            made.writestr(f"woof/hex/libexec/{name}", data)
        made.writestr("gpuwm_hex-9.9.9.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-manylinux_2_28_x86_64\n")
        made.writestr("gpuwm_hex-9.9.9.dist-info/RECORD", "stale\n")
    return wheel


def test_the_windows_wheel_carries_windows_programs_under_the_names_the_package_asks_for(tmp_path):
    wheel = _linux_wheel(tmp_path, {"rw_wrfbatch": ELF, "librw_surface.so": ELF, "hex_gpmetis": ELF,
                                    "rw_series.json": b"{}"})
    programs = tmp_path / "programs"
    programs.mkdir()
    (programs / "rw_wrfbatch.exe").write_bytes(MZ + b"renderer")
    (programs / "rw_surface.dll").write_bytes(MZ + b"surface")
    target, left_out = build_windows_wheel.convert(wheel, programs, tmp_path / "dist")
    assert target.name == "gpuwm_hex-9.9.9-py3-none-win_amd64.whl"
    assert left_out == ["hex_gpmetis"]
    with zipfile.ZipFile(target) as made:
        names = set(made.namelist())
        assert {"woof/hex/libexec/rw_wrfbatch.exe", "woof/hex/libexec/rw_surface.dll",
                "woof/hex/libexec/rw_series.json"} <= names
        assert not any(name.endswith(("/rw_wrfbatch", "/librw_surface.so", "/hex_gpmetis")) for name in names)
        assert "Tag: py3-none-win_amd64" in made.read("gpuwm_hex-9.9.9.dist-info/WHEEL").decode()
        record = dict(line.split(",", 1) for line in made.read("gpuwm_hex-9.9.9.dist-info/RECORD").decode().split())
        data = made.read("woof/hex/libexec/rw_wrfbatch.exe")
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        assert record["woof/hex/libexec/rw_wrfbatch.exe"] == f"sha256={digest},{len(data)}"


def test_a_program_without_a_windows_build_stops_the_wheel_by_name(tmp_path):
    wheel = _linux_wheel(tmp_path, {"rw_mpas_stream": ELF})
    (tmp_path / "programs").mkdir()
    with pytest.raises(SystemExit, match="rw_mpas_stream"):
        build_windows_wheel.convert(wheel, tmp_path / "programs", tmp_path / "dist")
    assert not list((tmp_path / "dist").glob("*.whl"))


def test_a_wheel_larger_than_pypi_takes_is_refused_and_not_left_behind(tmp_path, monkeypatch):
    wheel = _linux_wheel(tmp_path, {"rw_wrfbatch": ELF})
    (tmp_path / "programs").mkdir()
    (tmp_path / "programs" / "rw_wrfbatch.exe").write_bytes(MZ)
    monkeypatch.setattr(build_windows_wheel, "PYPI_BYTES", 100)
    with pytest.raises(SystemExit, match="PyPI takes 100 at most"):
        build_windows_wheel.convert(wheel, tmp_path / "programs", tmp_path / "dist")
    assert not list((tmp_path / "dist").glob("*.whl"))


READ_RS = '''impl RangeSource for FileSource {
    fn read(&self, r: ByteRange) -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        let end = (r.offset + r.len).min(self.len);
        if r.offset >= end {
            return Ok(Vec::new());
        }
        let mut buf = vec![0u8; (end - r.offset) as usize];
        self.file.read_exact_at(&mut buf, r.offset).map_err(|e| crate::Error(e.to_string()))?;
        Ok(buf)
    }
}
'''


def test_the_store_mesh_reader_is_written_for_windows_in_a_copy_and_the_pinned_file_is_kept(tmp_path):
    name = "tools/rustwx/crates/rw-store-mesh/src/read.rs"
    pinned, copy = tmp_path / "pinned" / name, tmp_path / "copy" / name
    pinned.parent.mkdir(parents=True)
    pinned.write_text(READ_RS)
    copy.parent.mkdir(parents=True)
    copy.hardlink_to(pinned)                        # as tools/build_windows_programs.sh copies a revision (cp -al)
    assert windows_source_fixes.apply(tmp_path / "copy") == [name]
    fixed = copy.read_text()
    assert "#[cfg(unix)]" in fixed and "std::os::windows::fs::FileExt::seek_read" in fixed
    assert "use std::os::unix::fs::FileExt;\n" not in fixed
    assert pinned.read_text() == READ_RS
    assert windows_source_fixes.apply(tmp_path / "copy") == []          # a second pass finds nothing to do

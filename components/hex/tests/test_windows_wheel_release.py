# SPDX-License-Identifier: Apache-2.0
"""The Windows wheel a release uploads is the Linux wheel the release workflow built, made for Windows.

THE BREAKAGE THIS PREVENTS: the Windows wheel is made beside the release from the sealed Linux wheel, while
publish.yml builds the Linux wheel again from the tag.  Uploaded unchecked, a Windows wheel made from another build
would install Python and data no Linux user of the release has.  ``build_windows_wheel.py --same-as`` makes it again
from the workflow's own wheel with its own programs and stops unless the bytes agree; publish.yml runs it before the
upload."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_windows_wheel  # noqa: E402

ELF, MZ = b"\x7fELF" + bytes(60), b"MZ" + bytes(62)


def _linux_wheel(folder: Path, module: str = "x = 1\n") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / "gpuwm_hex-9.9.9-py3-none-manylinux_2_28_x86_64.whl"
    stamp = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(wheel, "w") as made:
        for name, data in (("woof/hex/__init__.py", module.encode()), ("woof/hex/libexec/rw_wrfbatch", ELF),
                           ("woof/hex/libexec/librw_surface.so", ELF), ("woof/hex/libexec/hex_gpmetis", ELF),
                           ("gpuwm_hex-9.9.9.dist-info/WHEEL",
                            b"Wheel-Version: 1.0\nTag: py3-none-manylinux_2_28_x86_64\n"),
                           ("gpuwm_hex-9.9.9.dist-info/RECORD", b"stale\n")):
            made.writestr(zipfile.ZipInfo(name, stamp), data)
    return wheel


def _windows_wheel(tmp_path: Path, linux: Path) -> Path:
    programs = tmp_path / "programs"
    programs.mkdir()
    (programs / "rw_wrfbatch.exe").write_bytes(MZ + b"renderer")
    (programs / "rw_surface.dll").write_bytes(MZ + b"surface")
    target, _ = build_windows_wheel.convert(linux, programs, tmp_path / "windows")
    return target


def test_the_windows_wheel_is_made_again_from_the_linux_wheel_byte_for_byte(tmp_path, capsys):
    linux = _linux_wheel(tmp_path / "linux")
    windows = _windows_wheel(tmp_path, linux)
    assert build_windows_wheel.main([str(linux), "--same-as", str(windows), "--out", str(tmp_path / "made")]) == 0
    assert "the same bytes" in capsys.readouterr().out


def test_a_windows_wheel_of_another_build_is_refused(tmp_path):
    windows = _windows_wheel(tmp_path, _linux_wheel(tmp_path / "earlier", "x = 0\n"))
    with pytest.raises(SystemExit, match="is not .* made for Windows"):
        build_windows_wheel.same_as(_linux_wheel(tmp_path / "linux"), windows, tmp_path / "made")


@pytest.mark.skipif(not (ROOT.parent / ".github" / "workflows" / "publish.yml").is_file(), reason="(WOOF) gpuwm-hex's own release workflow")
def test_the_release_workflow_uploads_a_windows_wheel_only_after_the_check():
    workflow = (ROOT.parent / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    publish = workflow[workflow.index("\n  publish:"):workflow.index("\n  release-assets:")]
    check = publish.index("--same-as")
    assert publish.index("tree/tools/build_windows_wheel.py") < check
    assert check < publish.index('cp "windows/$windows" dist/') < publish.index("pypa/gh-action-pypi-publish")
    assert "contents: read" in publish and "id-token: write" in publish

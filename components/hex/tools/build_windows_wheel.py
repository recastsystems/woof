#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The Windows wheel of a finished Linux wheel: the same Python and data, the native programs as .exe and .dll.

    python tools/build_windows_wheel.py gpuwm_hex-X.Y.Z-py3-none-manylinux_2_28_x86_64.whl PROGRAMS --out DIR

PROGRAMS is the ``programs`` folder tools/build_windows_programs.sh wrote.  The Python side is one source for both
systems, so the wheel is made from the released Linux one and not built a second time: every program of
``woof/hex/libexec`` is replaced by its Windows build under the name the package asks for there, the platform tag and the
record are rewritten, and nothing else changes.  A program that has no Windows build stops the tool by name unless
:data:`LINUX_ONLY` says what its absence means.

    python tools/build_windows_wheel.py gpuwm_hex-X.Y.Z-py3-none-manylinux_2_28_x86_64.whl \
        --same-as gpuwm_hex-X.Y.Z-py3-none-win_amd64.whl --out DIR

makes the Windows wheel again from the Linux one with the given Windows wheel's own programs, and stops unless the two
are the same bytes: the release workflow's proof that the Windows wheel attached to a release is the wheel it built,
made for Windows (the conversion keeps every member's date, so it is the same file each time)."""
from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path
import re
import sys
import zipfile

TAG = "py3-none-win_amd64"
LIBEXEC = "woof/hex/libexec/"
#: The Linux programs a Windows install does without, and what it does instead.
LINUX_ONLY = {
    "hex_gpmetis": "a run on Windows uses one card, so no mesh is divided",
    "ad-binder": "the differentiable engine runs on Linux",
    "libhexad_phys.so": "the differentiable engine runs on Linux",
    "libgpuwm_hex_vfd.so": "history files are written through Windows' own file cache",
    "libhex_history_deflate.so": "history files are compressed by the netCDF library on one thread",
    "libhex_s2s_zarr.so": "the seasonal reference reads its archive on Linux",
}
#: Its name carries a digest of its source and system, and Windows' own float functions stand in for it.
LINUX_ONLY_PATTERN = re.compile(r"libhex_libm_batch-[0-9a-f]{64}\.so")


#: PyPI takes no larger file; a Windows wheel of 132 MB was made on 22 Dec 2026 and would have stopped the upload.
PYPI_BYTES = 100 * 1024 * 1024


def windows_name(name: str) -> str:
    """``libx.so`` is ``x.dll`` and ``program`` is ``program.exe``."""
    if name.endswith(".so"):
        return name.removeprefix("lib").removesuffix(".so") + ".dll"
    return name + ".exe"


def _digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def convert(wheel: Path, programs: Path, out: Path) -> tuple[Path, list[str]]:
    """Write the Windows wheel into ``out``; return its path and the programs left out."""
    name = re.sub(r"-py3-none-[^-]+\.whl$", f"-{TAG}.whl", wheel.name)
    if name == wheel.name:
        raise SystemExit(f"{wheel.name} is not a py3-none platform wheel")
    out.mkdir(parents=True, exist_ok=True)
    target, record, left_out, missing = out / name, [], [], []
    with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as made:
        def put(info: zipfile.ZipInfo, path: str, data: bytes) -> None:
            entry = zipfile.ZipInfo(path, info.date_time)
            entry.compress_type, entry.external_attr = zipfile.ZIP_DEFLATED, info.external_attr
            made.writestr(entry, data)
            record.append(f"{path},{_digest(data)},{len(data)}")

        for info in source.infolist():
            path, data = info.filename, source.read(info)
            if info.is_dir() or path.endswith(".dist-info/RECORD"):
                continue
            program = path.removeprefix(LIBEXEC)
            if path.startswith(LIBEXEC) and data[:4] == b"\x7fELF":
                built = programs / windows_name(program)
                if built.is_file():
                    if built.read_bytes()[:2] != b"MZ":
                        raise SystemExit(f"{built} is not a Windows program")
                    put(info, LIBEXEC + built.name, built.read_bytes())
                elif program in LINUX_ONLY or LINUX_ONLY_PATTERN.fullmatch(program):
                    left_out.append(program)
                else:
                    missing.append(program)
                continue
            if data[:4] == b"\x7fELF":
                raise SystemExit(f"{path} is a Linux program outside {LIBEXEC}")
            if path.endswith(".dist-info/WHEEL"):
                data = re.sub(rb"(?m)^Tag: .*$", f"Tag: {TAG}".encode(), data)
            put(info, path, data)
        if missing:
            target_error = f"no Windows build in {programs} for: {', '.join(sorted(missing))}"
        else:
            info = next(entry for entry in source.infolist() if entry.filename.endswith(".dist-info/RECORD"))
            made.writestr(zipfile.ZipInfo(info.filename, info.date_time),
                          "\n".join([*record, f"{info.filename},,"]) + "\n", zipfile.ZIP_DEFLATED)
            target_error = None
    if not target_error and target.stat().st_size > PYPI_BYTES:
        target_error = (f"{target.name} has {target.stat().st_size:,} bytes; PyPI takes {PYPI_BYTES:,} at most. "
                        "Look for a program that carries code it never calls (tools/build_windows_programs.sh).")
    if target_error:
        target.unlink()
        raise SystemExit(target_error)
    return target, left_out


def programs_of(windows_wheel: Path, folder: Path) -> Path:
    """The Windows programs a Windows wheel carries, written into ``folder`` under their names there."""
    with zipfile.ZipFile(windows_wheel) as source:
        for info in source.infolist():
            name = info.filename
            if name.startswith(LIBEXEC) and name.endswith((".exe", ".dll")):
                path = folder / name.removeprefix(LIBEXEC)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source.read(info))
    return folder


def same_as(wheel: Path, windows_wheel: Path, out: Path) -> Path:
    """Make ``windows_wheel`` again from the Linux ``wheel`` with its own programs; stop unless the bytes agree.

    THE BREAKAGE THIS PREVENTS: the Windows wheel is built beside the release from the sealed Linux wheel, and the
    release workflow builds the Linux wheel again from the tag.  Uploaded unchecked, a Windows wheel made from another
    build (an earlier commit, a changed table) would install Python and data that no Linux user of the release has."""
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        programs = programs_of(windows_wheel, Path(folder) / "programs")
        target, _ = convert(wheel, programs, out)
    if target.resolve() == windows_wheel.resolve():
        raise SystemExit(f"--out {out} holds {windows_wheel.name} itself; name another folder")
    if target.read_bytes() != windows_wheel.read_bytes():
        raise SystemExit(f"{windows_wheel.name} is not {wheel.name} made for Windows: its Python, data or record "
                         f"differ from the wheel made again here ({target})")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("wheel", type=Path, help="the finished Linux wheel")
    parser.add_argument("programs", type=Path, nargs="?", help="the folder of Windows programs")
    parser.add_argument("--same-as", type=Path, metavar="WINDOWS_WHEEL",
                        help="take this Windows wheel's programs and stop unless the wheel made again is its bytes")
    parser.add_argument("--out", type=Path, default=Path("dist"))
    arguments = parser.parse_args(argv)
    if (arguments.programs is None) == (arguments.same_as is None):
        parser.error("give the folder of Windows programs or --same-as WINDOWS_WHEEL")
    if arguments.same_as is not None:
        same_as(arguments.wheel, arguments.same_as, arguments.out)
        print(f"{arguments.same_as.name}: the same bytes as {arguments.wheel.name} made for Windows")
        return 0
    target, left_out = convert(arguments.wheel, arguments.programs, arguments.out)
    print(f"{target} ({target.stat().st_size / 1e6:.0f} MB)")
    for name in sorted(left_out):
        print(f"  without {name}: {LINUX_ONLY.get(name, 'Windows float functions are used')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

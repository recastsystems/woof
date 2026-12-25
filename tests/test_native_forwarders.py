"""woof's old program folder answers for published packages that read it.

woof hex through 0.7.14 and recast-woof-nam through 0.3.3 build
``<woof>/libexec/bridges/<name>`` themselves and accept any newer woof.
Beside the first woof without programs there, hex lost its HRRR surface start
and its WPS writer, and woof-nam every GRIB start and its history files.
"""

from __future__ import annotations

import os
import runpy
import shutil
import signal
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from woof import bridge_assets, bridges, native_forwarders

ROOT = Path(__file__).resolve().parents[1]
VERSION = "9.9.9"
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the forwarders serve Linux")
compiler = pytest.mark.skipif(shutil.which("cc") is None, reason="builds a small library")


@pytest.fixture()
def site(tmp_path):
    """A read-only site-packages, its path holding a space, with both packages."""

    root = tmp_path / "a home" / "site-packages"
    old = root / "woof" / native_forwarders.SUBDIR
    old.mkdir(parents=True)
    for name, data in native_forwarders.contents(VERSION).items():
        (old / name).write_bytes(data)
        (old / name).chmod(0o755)
    new = root / "recast_woof_native" / "bridges"
    new.mkdir(parents=True)
    (root / "recast_woof_native" / "VERSION").write_text(VERSION + "\n", encoding="utf-8")
    yield root
    for path in (root, *root.rglob("*")):
        if path.is_dir():
            path.chmod(0o755)


def _program(site: Path, text: str, name: str = "grib2_dump") -> Path:
    path = site / "recast_woof_native" / "bridges" / name
    path.write_text(f"#!{sys.executable}\n{text}", encoding="utf-8")
    path.chmod(0o755)
    for folder in (site, *(p for p in site.rglob("*") if p.is_dir())):
        folder.chmod(0o555)
    return site / "woof" / native_forwarders.SUBDIR / name


@linux
def test_the_program_gets_the_arguments_and_streams_and_its_exit_code_comes_back(site):
    old = _program(site, "import sys\nsys.stdout.buffer.write(sys.stdin.buffer.read()[::-1])\n"
                         "sys.stderr.write(repr(sys.argv[1:]))\nraise SystemExit(37)\n")
    arguments = ["a b", "", "*", "$HOME", "--x='y'"]
    done = subprocess.run([str(old), *arguments], input=b"\x00\xff\n1", capture_output=True, timeout=60)
    assert (done.returncode, done.stdout, done.stderr.decode()) == (37, b"1\n\xff\x00", repr(arguments))


@linux
def test_a_signal_reaches_the_program_and_its_death_is_seen(site):
    old = _program(site, "import os, time\nprint(os.getpid(), flush=True)\ntime.sleep(60)\n")
    with subprocess.Popen([str(old)], stdout=subprocess.PIPE) as child:
        assert int(child.stdout.readline()) == child.pid, "the program took the script's place"
        child.send_signal(signal.SIGTERM)
        assert child.wait(timeout=30) == -signal.SIGTERM


@linux
def test_the_caller_may_name_it_by_a_link_a_relative_path_or_the_search_path(site, tmp_path):
    old = _program(site, "print('here')\n")
    link = tmp_path / "link"
    link.symlink_to(old)
    for command, options in (([str(link)], {}), ([f"./{old.name}"], {"cwd": old.parent}),
                             (["sh", "-c", old.name], {"env": {**os.environ, "PATH": f"{old.parent}:{os.environ['PATH']}"}})):
        assert subprocess.run(command, capture_output=True, text=True, timeout=60, **options).stdout == "here\n"


@linux
@compiler
def test_a_system_install_with_the_library_under_lib64_is_found(tmp_path):
    name = native_forwarders.LIBRARIES[0]
    pure = tmp_path / "a prefix" / "lib" / "python3.12" / "site-packages"
    platform = tmp_path / "a prefix" / "lib64" / "python3.12" / "site-packages"
    old = pure / "woof" / native_forwarders.SUBDIR / name
    old.parent.mkdir(parents=True)
    old.write_bytes(native_forwarders.library(name))
    (platform / "recast_woof_native" / "bridges").mkdir(parents=True)
    source = tmp_path / "lib64.c"
    source.write_text("int which(void) { return 64; }\n", encoding="utf-8")
    subprocess.run(["cc", "-shared", "-fPIC", "-o", str(platform / "recast_woof_native" / "bridges" / name), str(source)],
                   check=True, timeout=60)
    code = "import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).which())"
    done = subprocess.run([sys.executable, "-c", code, str(old)], capture_output=True, text=True, timeout=60)
    assert done.stdout == "64\n", done.stderr


@linux
def test_a_system_install_with_the_programs_under_lib64_is_found(tmp_path):
    """pip puts a pure wheel in purelib and a platform wheel in platlib, two folders on Red Hat's system Python."""

    pure = tmp_path / "a prefix" / "lib" / "python3.12" / "site-packages"
    platform = tmp_path / "a prefix" / "lib64" / "python3.12" / "site-packages"
    old = pure / "woof" / native_forwarders.SUBDIR / "grib2_dump"
    old.parent.mkdir(parents=True)
    old.write_bytes(native_forwarders.script("grib2_dump", VERSION))
    old.chmod(0o755)
    (platform / "recast_woof_native" / "bridges").mkdir(parents=True)
    (platform / "recast_woof_native" / "VERSION").write_text(VERSION + "\n", encoding="utf-8")
    _program(platform, "print('lib64')\n")
    try:
        done = subprocess.run([str(old)], capture_output=True, text=True, timeout=60)
    finally:
        for folder in (platform, *(p for p in platform.rglob("*") if p.is_dir())):
            folder.chmod(0o755)
    assert (done.returncode, done.stdout) == (0, "lib64\n"), done.stderr


@linux
@pytest.mark.parametrize("state, words", [
    ("missing", "not installed beside woof. Run: python -m pip install recast-woof-rda==9.9.9"),
    ("another", "recast-woof-rda 1.0.0 is installed. Run: python -m pip install recast-woof-rda==9.9.9"),
    ("empty", "has no grib2_dump for this system")])
def test_a_program_that_is_not_there_is_refused_by_name(site, state, words):
    old = site / "woof" / native_forwarders.SUBDIR / "grib2_dump"
    if state == "missing":
        shutil.rmtree(site / "recast_woof_native")
    if state == "another":
        _program(site, "print('wrong release')\n")
        (site / "recast_woof_native" / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    done = subprocess.run([str(old)], capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stdout) == (127, "")
    assert "REFUSED" in done.stderr and words in done.stderr


@linux
@compiler
def test_the_library_is_the_one_in_gpuwm_native(site, tmp_path, monkeypatch):
    """dlopen of the old path finds the symbols, and no other library of that name answers."""

    name = native_forwarders.LIBRARIES[0]
    for folder, answer in ((site / "recast_woof_native" / "bridges", 7), (tmp_path / "other", 8)):
        folder.mkdir(exist_ok=True)
        source = tmp_path / f"{answer}.c"
        source.write_text(f"int which(void) {{ return {answer}; }}\n", encoding="utf-8")
        subprocess.run(["cc", "-shared", "-fPIC", "-o", str(folder / name), str(source)], check=True, timeout=60)
    old = site / "woof" / native_forwarders.SUBDIR / name
    code = "import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).which())"
    done = subprocess.run([sys.executable, "-c", code, str(old)], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "LD_LIBRARY_PATH": str(tmp_path / "other")})
    assert done.stdout == "7\n", done.stderr


def test_every_name_is_carried_by_gpuwm_native():
    carried = {bridge_assets.artifact_filename(artifact, "linux-x86_64"): artifact.kind
               for artifact in bridge_assets.wheel_artifacts()}
    for name in native_forwarders.PROGRAMS:
        assert carried.get(name) == "executable", name
    for name in native_forwarders.LIBRARIES:
        assert carried.get(name) == "library", name


def test_gpuwm_itself_never_reads_the_old_folder():
    """A missing recast-woof-rda must reach woof's own refusal, not the forwarder's."""

    old = Path(bridges.__file__).resolve().parent / native_forwarders.SUBDIR
    assert not [path for path in bridges.bridge_candidates("grib2_dump") if old in path.parents]


@pytest.fixture()
def build(monkeypatch):
    """The functions of setup.py, loaded without building anything."""

    if not (ROOT / "setup.py").is_file():
        pytest.skip("needs the source tree")
    monkeypatch.setattr(pytest.importorskip("setuptools"), "setup", lambda **kwargs: None)
    return runpy.run_path(str(ROOT / "setup.py"), run_name="setup_under_test")


def test_the_wheel_build_leaves_only_the_forwarders_in_the_folder(build, tmp_path):
    """A build tree of 3.0.19 still holds that release's programs there."""

    folder = tmp_path / "woof" / native_forwarders.SUBDIR
    folder.mkdir(parents=True)
    for stale in ("rw_zarr", "grib2_dump", "BUNDLE.json"):
        (folder / stale).write_bytes(b"3.0.19")
    build["_write_forwarders"](tmp_path / "woof", VERSION)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == native_forwarders.contents(VERSION)
    if os.name == "posix":
        assert all(os.access(path, os.X_OK) for path in folder.iterdir())


def test_a_wheel_packed_without_modes_gets_them(build, tmp_path):
    """pip keeps an execute bit only when the wheel records a regular file that has one."""

    wheel = tmp_path / "gpuwm-9.9.9-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("woof/a.py", "x = 1\n")
        archive.writestr(f"woof/{native_forwarders.SUBDIR}/grib2_dump", native_forwarders.script("grib2_dump", VERSION))
    build["_mark_forwarders_executable"](wheel)
    with zipfile.ZipFile(wheel) as archive:
        modes = {info.filename: info.external_attr >> 16 for info in archive.infolist()}
        assert archive.read("woof/a.py") == b"x = 1\n"
    assert modes[f"woof/{native_forwarders.SUBDIR}/grib2_dump"] == 0o100755
    assert modes["woof/a.py"] & 0o111 == 0

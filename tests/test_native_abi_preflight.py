"""The native ABI preflight (tools/battery/native_abi_preflight.py) on real ELF files of this host.

Breakage it prevents: revamp v2 patch 11 as delivered read SHT_GNU_versym (0x6fffffff) as the version-needs
section, so every real versioned ELF read as invalid and every native set was refused, the box-built one included.
Its own tests built synthetic ELFs with the same constant and passed. These tests read real files only.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools.battery import native_abi_preflight as m

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux ELF natives")


def _real_executables() -> list[Path]:
    found = []
    for name in ("ls", "sh", "cp"):
        where = shutil.which(name)
        if where and m.is_elf_file(Path(os.path.realpath(where))):
            found.append(Path(os.path.realpath(where)))
    if not found:
        pytest.skip("no ELF executable found on PATH")
    return found


def test_the_verneed_reader_agrees_with_readelf_on_real_binaries():
    readelf = shutil.which("readelf")
    if not readelf:
        pytest.skip("readelf is not installed")
    for path in _real_executables():
        text = subprocess.run([readelf, "-V", "--wide", str(path)], capture_output=True, text=True, check=True).stdout
        expected = {lib: set(tags) for lib, tags in m.parse_readelf_verneed(text).items()}
        assert expected, f"readelf lists no version needs for {path}"
        assert {lib: set(tags) for lib, tags in m.parse_elf_file(path).verneed.items()} == expected


def test_a_real_binary_is_refused_below_its_glibc_and_passed_at_it():
    path = _real_executables()[0]
    need = m.parse_elf_file(path).max_versions["GLIBC"]
    at = m.check_artifact(path, m.HostAbi(arch=m.normalize_arch(os.uname().machine), glibc=need),
                          run_runtime_checks=False)
    below = m.check_artifact(path, m.HostAbi(arch=m.normalize_arch(os.uname().machine), glibc="2.0"),
                             run_runtime_checks=False)
    assert at.ok, at.errors
    assert not below.ok and any(e.startswith("NATIVE_ABI_MISMATCH:") and f"GLIBC_{need}" in e
                                for e in below.errors)


def test_an_executable_is_never_started(tmp_path, monkeypatch):
    path = _real_executables()[0]
    calls = []
    real = subprocess.run

    def spy(argv, *args, **kwargs):
        calls.append([str(a) for a in argv])
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(m.subprocess, "run", spy)
    result = m.check_artifact(path, m.detect_host_abi())
    assert result.ok, result.errors
    assert calls and all(call[0] != str(path) for call in calls), calls
    assert result.checks["exec"].startswith("not started")


def test_a_library_load_runs_in_a_child_and_its_failure_is_reported(tmp_path):
    bogus = tmp_path / "libbogus.so"
    bogus.write_bytes(b"not an ELF library\n")
    with pytest.raises(OSError) as raised:
        m._default_cdll_loader(bogus)
    assert "child exit" in str(raised.value)
    assert str(bogus) not in Path("/proc/self/maps").read_text()


def test_a_failed_or_missing_ldd_fails_closed():
    path = _real_executables()[0]
    host = m.detect_host_abi()

    def no_ldd(_path):
        raise OSError("neither ldd nor a dynamic loader was found on this host")

    def timed_out(_path):
        raise subprocess.TimeoutExpired("ldd", m.PROBE_TIMEOUT_S)

    def odd_exit(_path):
        return 1, "", "something the patterns do not name"

    for runner in (no_ldd, timed_out, odd_exit):
        result = m.check_artifact(path, host, ldd_runner=runner)
        assert not result.ok and result.checks["ldd"].startswith("FAIL"), (runner.__name__, result)


def test_tipbuild_env_words_and_folders_are_not_missing_artifacts(tmp_path):
    binary = _real_executables()[0]
    env = tmp_path / "env.sh"
    env.write_text(
        f"export WOOF_TIPBUILD_KEY=a50d163c424c525f GPUWM_TIPBUILD_DIR={tmp_path} "
        "GPUWM_TIPBUILD_COMMIT=78768c6571e14b387f45c3debb743d3872c5a832\n"
        f"export GPUWM_RW_FETCH={binary}\n", encoding="utf-8")
    targets, missing = m.discover_targets(env_files=[env])
    assert missing == [] and binary in targets
    environ = {"WOOF_FETCH_LOCK_ROOT": str(tmp_path / "made-on-first-use"), "WOOF_SURFACE_OBS_CACHE": str(tmp_path),
               "GPUWM_RW_FETCH": str(binary)}
    targets, missing = m.discover_targets(check_env=True, environ=environ)
    assert missing == [] and targets == [binary]


def test_zero_natives_fail_when_natives_are_required(tmp_path):
    assert m.main(["--tree", str(tmp_path), "--require-nonempty"]) == 2
    assert m.main(["--tree", str(tmp_path)]) == 0

"""Fail-closed Linux native ELF ABI preflight before Stage 1 or GPU legs start.

Prevents shipping or reusing Linux native artifacts compiled against a newer
system C/C++ runtime (for example GLIBC_2.43) onto a target test image with an
older runtime (for example GLIBC_2.39), which otherwise causes hundreds of
environment-only test failures after workers have already started.

Checks every discovered staged ELF executable and shared library in < 2 s:
  1. Pure-Python ELF32/ELF64 parser (zero external binary dependency) reading
     ELF headers, program headers (PT_INTERP), SHT_DYNAMIC (DT_NEEDED), and
     SHT_GNU_verneed (Elf_Verneed / Elf_Vernaux) to verify every required
     GLIBC_X.Y / GLIBCXX_X.Y / CXXABI_X.Y / GCC_X.Y symbol version <= the
     target host's runtime (and matching target CPU architecture).
  2. Live load / link check on Linux, each bounded by PROBE_TIMEOUT_S and failing closed
     on a timeout, a missing ldd/loader or any non-zero loader exit:
     - Every dynamically linked ELF: ldd (the loader in trace mode: it maps and
       version-checks the dependencies and never runs the program or any constructor).
     - Shared libraries (.so): ctypes.CDLL(..., mode=os.RTLD_NOW) in a child Python
       process (never in the caller's process). This runs the library's constructors;
       the Rust cdylibs of a50d163c424c525f load in 0.02-0.08 s and write no file.
     - Executables are never started: a --version/--help probe ran work in some of
       our binaries (mesh304_probe builds a mesh) and failed others that load fine
       (coord_probe and rw_wxtiles panic on an unknown argument, exit 101).
  3. Fails closed with exit code 2 and a crisp, actionable diagnostic:
     NATIVE_ABI_MISMATCH: <binary> requires GLIBC_2.43 > host GLIBC_2.39, rebuild on box or manylinux container

Standalone by design: uses only the Python standard library so it can be run
either inside the repository (`python -m tools.battery.native_abi_preflight`)
or copied directly onto a remote test box beside worker scripts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import ctypes.util
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from typing import Callable, Iterable, Sequence

SCHEMA = "arwen.native-abi-preflight.v1"

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2

ET_EXEC = 2
ET_DYN = 3

PT_INTERP = 3

SHT_STRTAB = 3
SHT_DYNAMIC = 6
SHT_GNU_VERDEF = 0x6FFFFFFD
SHT_GNU_VERNEED = 0x6FFFFFFE
SHT_GNU_VERSYM = 0x6FFFFFFF

DT_NULL = 0
DT_NEEDED = 1
DT_SONAME = 14
DT_RPATH = 15
DT_RUNPATH = 29
DT_FLAGS_1 = 0x6FFFFFFB
DF_1_PIE = 0x08000000

VER_FLG_BASE = 0x1

EM_386 = 3
EM_ARM = 40
EM_X86_64 = 62
EM_AARCH64 = 183
EM_RISCV = 243

MACHINE_TO_ARCH: dict[int, str] = {
    EM_386: "i386",
    EM_ARM: "arm",
    EM_X86_64: "x86_64",
    EM_AARCH64: "aarch64",
    EM_RISCV: "riscv64",
}

ARCH_ALIASES: dict[str, str] = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "x64": "x86_64",
    "aarch64": "aarch64",
    "arm64": "aarch64",
    "i386": "i386",
    "i686": "i386",
    "riscv64": "riscv64",
}

# Standard dynamic-linker failure signatures from ld.so / ldd / ctypes.CDLL.
_VERSION_NOT_FOUND_RE = re.compile(
    r"version\s+[`'\"]?([A-Za-z0-9_+]+_[0-9]+(?:\.[0-9]+)*)[`'\"]?\s+not found"
    r"|\b((?:GLIBC|GLIBCXX|CXXABI|GCC)_[0-9]+(?:\.[0-9]+)*)\s+not found",
    re.IGNORECASE,
)
_LDD_NOT_FOUND_RE = re.compile(r"^\s*(\S+)\s*=>\s*not found\b", re.MULTILINE)
_LIBC_VER_RE = re.compile(r"(\d+\.\d+(?:\.\d+)?)")
_EXPORT_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.+?)\s*$")

#: Directories skipped when scanning cargo target/release trees.
_CARGO_SKIP_DIRS = frozenset({
    "build", "deps", "examples", "incremental", ".fingerprint", "native",
})

#: Timeout (seconds) for one ldd call or one child CDLL load. Each takes well under 0.1 s on a development machine; the bound is
#: generous so a loaded box (eight checks at once beside a running stage) does not read as a broken native.
PROBE_TIMEOUT_S = 30.0

#: Child process that loads one library with RTLD_NOW, so constructors run outside the caller and under a timeout.
_CDLL_CHILD = "import ctypes, os, sys\nctypes.CDLL(sys.argv[1], mode=getattr(os, 'RTLD_NOW', 2))\n"


@dataclass(frozen=True)
class ElfMetadata:
    """Static metadata parsed directly from an ELF binary's headers and sections."""

    elf_class: int
    little_endian: bool
    e_type: int
    e_machine: int
    arch: str
    kind: str  # "executable" | "library" | "other"
    has_interp: bool
    is_pie: bool
    soname: str | None
    needed: tuple[str, ...]
    verneed: dict[str, tuple[str, ...]]
    verdef: tuple[str, ...]
    rpath: tuple[str, ...] = ()
    runpath: tuple[str, ...] = ()

    @property
    def max_versions(self) -> dict[str, str]:
        """Maximum required version string per symbol family (e.g. {'GLIBC': '2.43'})."""
        best: dict[str, tuple[tuple[int, ...], str]] = {}
        for tags in self.verneed.values():
            for tag in tags:
                family, _, ver = tag.partition("_")
                key = version_key(ver)
                if not family or key is None:
                    continue
                prev = best.get(family)
                if prev is None or key > prev[0]:
                    best[family] = (key, ver)
        return {family: ver for family, (_, ver) in sorted(best.items())}


@dataclass(frozen=True)
class HostAbi:
    """Target host runtime ABI ceiling."""

    arch: str
    glibc: str | None = None
    glibcxx: str | None = None
    cxxabi: str | None = None
    gcc: str | None = None
    sources: dict[str, str] = field(default_factory=dict)

    def ceiling_for(self, family: str) -> str | None:
        return {
            "GLIBC": self.glibc,
            "GLIBCXX": self.glibcxx,
            "CXXABI": self.cxxabi,
            "GCC": self.gcc,
        }.get(family)


@dataclass(frozen=True)
class ArtifactResult:
    """Verification verdict for a single staged native artifact."""

    path: str
    kind: str
    ok: bool
    arch: str | None = None
    needed: tuple[str, ...] = ()
    max_versions: dict[str, str] = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    checks: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "kind": self.kind,
            "ok": self.ok,
            "arch": self.arch,
            "needed": list(self.needed),
            "max_versions": dict(self.max_versions),
            "errors": list(self.errors),
            "checks": dict(self.checks),
        }


@dataclass(frozen=True)
class PreflightReport:
    """Aggregate verdict of a native ABI preflight run."""

    ok: bool
    host: HostAbi
    artifacts: tuple[ArtifactResult, ...]
    missing_artifacts: tuple[str, ...]
    elapsed_s: float
    errors: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "status": "PASS" if self.ok else "FAIL",
            "host": {
                "arch": self.host.arch,
                "glibc": self.host.glibc,
                "glibcxx": self.host.glibcxx,
                "cxxabi": self.host.cxxabi,
                "gcc": self.host.gcc,
                "sources": dict(self.host.sources),
            },
            "checked_count": len(self.artifacts),
            "passed_count": sum(1 for a in self.artifacts if a.ok),
            "failed_count": sum(1 for a in self.artifacts if not a.ok) + len(self.missing_artifacts),
            "elapsed_s": round(self.elapsed_s, 4),
            "missing_artifacts": list(self.missing_artifacts),
            "failures": list(self.errors),
            "artifacts": [a.to_dict() for a in self.artifacts],
        }


def version_key(version: str | None) -> tuple[int, ...] | None:
    """Convert a dotted numeric symbol version like '2.43' or '3.4.32' to a comparable tuple."""
    if not version:
        return None
    parts = version.strip().split(".")
    if not parts or not all(part.isdigit() for part in parts):
        return None
    nums = [int(part) for part in parts]
    while len(nums) > 2 and nums[-1] == 0:
        nums.pop()
    return tuple(nums)


def normalize_arch(name: str | None) -> str:
    if not name:
        return "unknown"
    low = name.strip().lower()
    return ARCH_ALIASES.get(low, low)


def _read_cstr(blob: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(blob):
        return ""
    end = blob.find(b"\x00", offset)
    if end == -1:
        end = len(blob)
    return blob[offset:end].decode("utf-8", errors="replace")


def is_elf_file(path: Path) -> bool:
    """True when ``path`` is a regular file beginning with the 4-byte ELF magic."""
    try:
        if not path.is_file():
            return False
        with path.open("rb") as handle:
            return handle.read(4) == ELF_MAGIC
    except OSError:
        return False


def parse_elf_bytes(data: bytes, *, filename: str = "") -> ElfMetadata:
    """Parse ELF32/ELF64 headers, DT_NEEDED, SHT_GNU_verneed, and SHT_GNU_verdef in pure Python."""
    if len(data) < 52 or data[:4] != ELF_MAGIC:
        raise ValueError("not a valid ELF binary (missing magic or truncated header)")
    elf_class = data[4]
    elf_data = data[5]
    if elf_class not in (ELFCLASS32, ELFCLASS64):
        raise ValueError(f"unsupported ELF class: {elf_class}")
    if elf_data not in (ELFDATA2LSB, ELFDATA2MSB):
        raise ValueError(f"unsupported ELF endianness: {elf_data}")
    endian = "<" if elf_data == ELFDATA2LSB else ">"

    if elf_class == ELFCLASS64:
        if len(data) < 64:
            raise ValueError("truncated ELF64 header")
        (
            _ident, e_type, e_machine, _e_version, _e_entry,
            e_phoff, e_shoff, _e_flags, _e_ehsize,
            e_phentsize, e_phnum, e_shentsize, e_shnum, _e_shstrndx,
        ) = struct.unpack_from(endian + "16sHHIQQQIHHHHHH", data, 0)
        shdr_fmt = endian + "IIQQQQIIQQ"
        shdr_min = 64
        phdr_type_fmt = endian + "I"
        dyn_fmt = endian + "qQ"
        dyn_size = 16
    else:
        (
            _ident, e_type, e_machine, _e_version, _e_entry,
            e_phoff, e_shoff, _e_flags, _e_ehsize,
            e_phentsize, e_phnum, e_shentsize, e_shnum, _e_shstrndx,
        ) = struct.unpack_from(endian + "16sHHIIIIIHHHHHH", data, 0)
        shdr_fmt = endian + "IIIIIIIIII"
        shdr_min = 40
        phdr_type_fmt = endian + "I"
        dyn_fmt = endian + "iI"
        dyn_size = 8

    # Program headers: check for PT_INTERP to distinguish executables (including PIE) from .so libs.
    has_interp = False
    if e_phoff and e_phentsize >= 4 and e_phnum:
        for i in range(min(e_phnum, 4096)):
            off = e_phoff + i * e_phentsize
            if off + 4 > len(data):
                break
            (p_type,) = struct.unpack_from(phdr_type_fmt, data, off)
            if p_type == PT_INTERP:
                has_interp = True
                break

    # Section headers.
    sections: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    if e_shoff and e_shentsize >= shdr_min:
        count = e_shnum
        if count == 0 and e_shoff + shdr_min <= len(data):
            sec0 = struct.unpack_from(shdr_fmt, data, e_shoff)
            count = int(sec0[5])  # sh_size of section 0 holds extended shnum
        for i in range(min(count, 65535)):
            off = e_shoff + i * e_shentsize
            if off + shdr_min > len(data):
                raise ValueError(f"truncated ELF section header table at index {i}")
            sections.append(struct.unpack_from(shdr_fmt, data, off))

    def _section_bytes(index: int) -> bytes:
        if index < 0 or index >= len(sections):
            return b""
        sh_offset = sections[index][4]
        sh_size = sections[index][5]
        if sh_offset < 0 or sh_size < 0 or sh_offset + sh_size > len(data):
            return b""
        return data[sh_offset : sh_offset + sh_size]

    needed: list[str] = []
    soname: str | None = None
    rpath: list[str] = []
    runpath: list[str] = []
    is_pie = False
    verneed: dict[str, list[str]] = {}
    verdef: list[str] = []

    for sec in sections:
        (_sh_name, sh_type, _sh_flags, _sh_addr, sh_offset, sh_size, sh_link, sh_info, _align, sh_entsize) = sec
        if sh_offset < 0 or sh_size < 0 or sh_offset + sh_size > len(data):
            continue

        if sh_type == SHT_DYNAMIC:
            strtab = _section_bytes(sh_link)
            step = sh_entsize if sh_entsize >= dyn_size else dyn_size
            pos = 0
            while pos + dyn_size <= sh_size:
                d_tag, d_val = struct.unpack_from(dyn_fmt, data, sh_offset + pos)
                pos += step
                if d_tag == DT_NULL:
                    break
                if d_tag == DT_NEEDED:
                    name = _read_cstr(strtab, d_val)
                    if name and name not in needed:
                        needed.append(name)
                elif d_tag == DT_SONAME:
                    soname = _read_cstr(strtab, d_val) or soname
                elif d_tag == DT_RPATH:
                    val = _read_cstr(strtab, d_val)
                    if val:
                        rpath.extend(p for p in val.split(":") if p)
                elif d_tag == DT_RUNPATH:
                    val = _read_cstr(strtab, d_val)
                    if val:
                        runpath.extend(p for p in val.split(":") if p)
                elif d_tag == DT_FLAGS_1:
                    if d_val & DF_1_PIE:
                        is_pie = True

        elif sh_type == SHT_GNU_VERNEED:
            strtab = _section_bytes(sh_link)
            sec_blob = data[sh_offset : sh_offset + sh_size]
            vn_off = 0
            visited_vn: set[int] = set()
            max_vn = max(sh_info, sh_size // 16, 1)
            for _ in range(max_vn):
                if vn_off in visited_vn or vn_off < 0 or vn_off + 16 > len(sec_blob):
                    break
                visited_vn.add(vn_off)
                vn_version, vn_cnt, vn_file, vn_aux, vn_next = struct.unpack_from(
                    endian + "HHIII", sec_blob, vn_off
                )
                if vn_version != 1:
                    raise ValueError(f"unsupported Elf_Verneed version {vn_version}")
                lib_name = _read_cstr(strtab, vn_file) or "<unknown>"
                tags = verneed.setdefault(lib_name, [])
                aux_off = vn_off + vn_aux
                visited_aux: set[int] = set()
                for _a in range(vn_cnt):
                    if aux_off in visited_aux or aux_off < 0 or aux_off + 16 > len(sec_blob):
                        break
                    visited_aux.add(aux_off)
                    _vna_hash, _vna_flags, _vna_other, vna_name, vna_next = struct.unpack_from(
                        endian + "IHHII", sec_blob, aux_off
                    )
                    tag = _read_cstr(strtab, vna_name)
                    if tag and tag not in tags:
                        tags.append(tag)
                    if vna_next == 0:
                        break
                    aux_off += vna_next
                if vn_next == 0:
                    break
                vn_off += vn_next

        elif sh_type == SHT_GNU_VERDEF:
            strtab = _section_bytes(sh_link)
            sec_blob = data[sh_offset : sh_offset + sh_size]
            vd_off = 0
            visited_vd: set[int] = set()
            max_vd = max(sh_info, sh_size // 20, 1)
            for _ in range(max_vd):
                if vd_off in visited_vd or vd_off < 0 or vd_off + 20 > len(sec_blob):
                    break
                visited_vd.add(vd_off)
                vd_version, vd_flags, _vd_ndx, vd_cnt, _vd_hash, vd_aux, vd_next = struct.unpack_from(
                    endian + "HHHHIII", sec_blob, vd_off
                )
                if vd_version != 1:
                    break
                if (vd_flags & VER_FLG_BASE) == 0 and vd_cnt >= 1:
                    aux_off = vd_off + vd_aux
                    if 0 <= aux_off and aux_off + 8 <= len(sec_blob):
                        vda_name, _vda_next = struct.unpack_from(endian + "II", sec_blob, aux_off)
                        tag = _read_cstr(strtab, vda_name)
                        if tag and tag not in verdef:
                            verdef.append(tag)
                if vd_next == 0:
                    break
                vd_off += vd_next

    # Classify executable vs shared library.
    lower_name = Path(filename).name.lower() if filename else ""
    looks_like_so = lower_name.endswith(".so") or ".so." in lower_name
    if e_type == ET_EXEC:
        kind = "executable"
    elif e_type == ET_DYN:
        if looks_like_so and not is_pie:
            kind = "library"
        elif is_pie or (has_interp and not looks_like_so):
            kind = "executable"
        else:
            kind = "library"
    else:
        kind = "other"

    return ElfMetadata(
        elf_class=elf_class,
        little_endian=(elf_data == ELFDATA2LSB),
        e_type=e_type,
        e_machine=e_machine,
        arch=MACHINE_TO_ARCH.get(e_machine, f"em_{e_machine}"),
        kind=kind,
        has_interp=has_interp,
        is_pie=is_pie,
        soname=soname,
        needed=tuple(needed),
        verneed={lib: tuple(tags) for lib, tags in verneed.items()},
        verdef=tuple(verdef),
        rpath=tuple(rpath),
        runpath=tuple(runpath),
    )


def parse_elf_file(path: Path) -> ElfMetadata:
    """Read and parse an ELF file from disk."""
    return parse_elf_bytes(path.read_bytes(), filename=path.name)


def parse_readelf_verneed(text: str) -> dict[str, tuple[str, ...]]:
    """Parse ``readelf -V --wide`` Version needs section into {soname: (ver, ...)}."""
    required: dict[str, list[str]] = {}
    active = False
    current_lib: str | None = None
    for line in text.splitlines():
        if line.startswith("Version ") and " section " in line:
            active = line.startswith("Version needs section ")
            current_lib = None
            continue
        if not active:
            continue
        file_match = re.search(r"\bFile:\s+(\S+)", line)
        if file_match:
            current_lib = file_match.group(1)
            required.setdefault(current_lib, [])
        name_match = re.search(r"\bName:\s+(\S+)", line)
        if name_match and current_lib is not None:
            tag = name_match.group(1)
            if tag not in required[current_lib]:
                required[current_lib].append(tag)
    return {lib: tuple(tags) for lib, tags in required.items()}


def parse_ldd_output(text: str) -> tuple[list[str], list[str]]:
    """Return ``(missing_libs, missing_symbol_versions)`` parsed from ldd output."""
    missing_libs = sorted(set(_LDD_NOT_FOUND_RE.findall(text)))
    missing_versions: list[str] = []
    for match in _VERSION_NOT_FOUND_RE.finditer(text):
        ver = match.group(1) or match.group(2)
        if ver and ver not in missing_versions:
            missing_versions.append(ver)
    return missing_libs, missing_versions


def _max_verdef_family(path: Path, family: str) -> str | None:
    try:
        meta = parse_elf_file(path)
    except (OSError, ValueError):
        return None
    best_key: tuple[int, ...] | None = None
    best_ver: str | None = None
    prefix = family + "_"
    for tag in meta.verdef:
        if not tag.startswith(prefix):
            continue
        ver = tag[len(prefix):]
        key = version_key(ver)
        if key is not None and (best_key is None or key > best_key):
            best_key, best_ver = key, ver
    return best_ver


def _locate_system_lib(soname: str, short_name: str) -> Path | None:
    candidates: list[Path] = []
    found = ctypes.util.find_library(short_name)
    if found:
        p = Path(found)
        if p.is_file():
            candidates.append(p)
        else:
            for base in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
                         "/lib/aarch64-linux-gnu", "/usr/lib/aarch64-linux-gnu",
                         "/lib64", "/usr/lib64", "/lib", "/usr/lib"):
                cand = Path(base) / found
                if cand.is_file():
                    candidates.append(cand)
    for base in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
                 "/lib/aarch64-linux-gnu", "/usr/lib/aarch64-linux-gnu",
                 "/lib64", "/usr/lib64", "/lib", "/usr/lib"):
        cand = Path(base) / soname
        if cand.is_file():
            candidates.append(cand)
    return candidates[0] if candidates else None


def detect_host_abi(
    *,
    glibc_override: str | None = None,
    glibcxx_override: str | None = None,
    cxxabi_override: str | None = None,
    gcc_override: str | None = None,
    arch_override: str | None = None,
    libstdcxx_path: Path | None = None,
    libgcc_path: Path | None = None,
) -> HostAbi:
    """Detect target host CPU architecture and max GLIBC / GLIBCXX / CXXABI / GCC versions."""
    sources: dict[str, str] = {}
    arch = normalize_arch(arch_override or platform.machine())
    sources["arch"] = "override" if arch_override else "platform.machine"

    glibc = glibc_override
    if glibc:
        sources["glibc"] = "override"
    else:
        if hasattr(os, "confstr"):
            try:
                raw = os.confstr("CS_GNU_LIBC_VERSION")
                if raw:
                    m = _LIBC_VER_RE.search(raw)
                    if m:
                        glibc = m.group(1)
                        sources["glibc"] = f"os.confstr({raw!r})"
            except (OSError, ValueError):
                pass
        if not glibc:
            try:
                lib_name, lib_ver = platform.libc_ver()
                if lib_name.lower() == "glibc" and lib_ver:
                    m = _LIBC_VER_RE.search(lib_ver)
                    if m:
                        glibc = m.group(1)
                        sources["glibc"] = f"platform.libc_ver({lib_ver!r})"
            except OSError:
                pass
        if not glibc and shutil.which("ldd"):
            try:
                done = subprocess.run(
                    ["ldd", "--version"], capture_output=True, text=True,
                    errors="replace", timeout=PROBE_TIMEOUT_S, stdin=subprocess.DEVNULL,
                )
                first = ((done.stdout or "") + "\n" + (done.stderr or "")).splitlines()
                for line in first[:3]:
                    if "glibc" in line.lower() or "gnu libc" in line.lower() or "ldd" in line.lower():
                        m = _LIBC_VER_RE.search(line)
                        if m:
                            glibc = m.group(1)
                            sources["glibc"] = f"ldd --version ({line.strip()[:60]})"
                            break
            except (OSError, subprocess.SubprocessError):
                pass
        if not glibc and sys.platform.startswith("linux"):
            try:
                fn = ctypes.CDLL(None).gnu_get_libc_version
                fn.restype = ctypes.c_char_p
                raw_ver = fn()
                if raw_ver:
                    m = _LIBC_VER_RE.search(raw_ver.decode("utf-8", errors="replace"))
                    if m:
                        glibc = m.group(1)
                        sources["glibc"] = "ctypes.gnu_get_libc_version"
            except (OSError, AttributeError):
                pass

    glibcxx = glibcxx_override
    cxxabi = cxxabi_override
    if glibcxx:
        sources["glibcxx"] = "override"
    if cxxabi:
        sources["cxxabi"] = "override"
    if (not glibcxx or not cxxabi) and (libstdcxx_path is not None or sys.platform.startswith("linux")):
        stdcxx = libstdcxx_path or _locate_system_lib("libstdc++.so.6", "stdc++")
        if stdcxx and stdcxx.is_file():
            if not glibcxx:
                glibcxx = _max_verdef_family(stdcxx, "GLIBCXX")
                if glibcxx:
                    sources["glibcxx"] = f"verdef:{stdcxx}"
            if not cxxabi:
                cxxabi = _max_verdef_family(stdcxx, "CXXABI")
                if cxxabi:
                    sources["cxxabi"] = f"verdef:{stdcxx}"

    gcc = gcc_override
    if gcc:
        sources["gcc"] = "override"
    elif libgcc_path is not None or sys.platform.startswith("linux"):
        gcc_lib = libgcc_path or _locate_system_lib("libgcc_s.so.1", "gcc_s")
        if gcc_lib and gcc_lib.is_file():
            gcc = _max_verdef_family(gcc_lib, "GCC")
            if gcc:
                sources["gcc"] = f"verdef:{gcc_lib}"

    return HostAbi(arch=arch, glibc=glibc, glibcxx=glibcxx, cxxabi=cxxabi, gcc=gcc, sources=sources)


def _format_mismatch(binary: str, family: str, required: str, host_ver: str) -> str:
    return (
        f"NATIVE_ABI_MISMATCH: {binary} requires {family}_{required} > "
        f"host {family}_{host_ver}, rebuild on box or manylinux container"
    )


def _default_ldd_runner(path: Path) -> tuple[int, str, str]:
    ldd = shutil.which("ldd")
    if ldd:
        cmd = [ldd, str(path)]
    else:
        loader = next(
            (Path(p) for p in ("/lib64/ld-linux-x86-64.so.2", "/lib/ld-linux-aarch64.so.1") if Path(p).is_file()),
            None,
        )
        if loader is None:
            raise OSError("neither ldd nor a dynamic loader was found on this host")
        cmd = [str(loader), "--list", str(path)]
    done = subprocess.run(
        cmd, capture_output=True, text=True, errors="replace",
        timeout=PROBE_TIMEOUT_S, stdin=subprocess.DEVNULL,
    )
    return done.returncode, done.stdout or "", done.stderr or ""


def _default_cdll_loader(path: Path) -> None:
    """Load ``path`` with RTLD_NOW in a child Python; raise OSError with the loader's message when it fails."""
    done = subprocess.run(
        [sys.executable, "-I", "-c", _CDLL_CHILD, str(path)], capture_output=True, text=True, errors="replace",
        timeout=PROBE_TIMEOUT_S, stdin=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        lines = [ln.strip() for ln in (done.stderr or "").splitlines() if ln.strip()]
        detail = lines[-1] if lines else f"child exited {done.returncode} with no message"
        if detail.startswith("OSError: "):
            detail = detail[len("OSError: "):]
        raise OSError(f"{detail} (child exit {done.returncode})")


def check_artifact(
    path: Path,
    host: HostAbi,
    *,
    run_runtime_checks: bool = True,
    cdll_loader: Callable[[Path], object] | None = None,
    ldd_runner: Callable[[Path], tuple[int, str, str]] | None = None,
) -> ArtifactResult:
    """Verify one staged ELF binary or shared library against ``host``."""
    label = str(path)
    errors: list[str] = []
    checks: dict[str, str] = {}

    try:
        meta = parse_elf_file(path)
    except (OSError, ValueError) as exc:
        msg = f"NATIVE_ABI_MISMATCH: {label} unreadable or invalid ELF ({exc}), rebuild on box or manylinux container"
        return ArtifactResult(path=label, kind="unknown", ok=False, errors=(msg,), checks={"elf": "FAIL"})

    checks["elf"] = f"OK ({meta.kind}, {meta.arch})"

    # 1. CPU architecture check.
    if host.arch not in ("", "unknown") and meta.arch != host.arch:
        errors.append(
            f"NATIVE_ABI_MISMATCH: {label} architecture {meta.arch} != host {host.arch} "
            ", rebuild on box or manylinux container"
        )
        checks["arch"] = f"FAIL ({meta.arch} != {host.arch})"
    else:
        checks["arch"] = f"OK ({meta.arch})"

    # 2. Pure-Python ELF VERNEED symbol-version ceiling check.
    verneed_failures = 0
    for lib_name, tags in meta.verneed.items():
        for tag in tags:
            if tag == "GLIBC_PRIVATE":
                errors.append(
                    f"NATIVE_ABI_MISMATCH: {label} requires private symbol {tag} ({lib_name}) "
                    ", rebuild on box or manylinux container"
                )
                verneed_failures += 1
                continue
            family, sep, req_ver = tag.partition("_")
            if not sep or not req_ver:
                continue
            req_key = version_key(req_ver)
            ceiling = host.ceiling_for(family)
            ceil_key = version_key(ceiling)
            if req_key is not None and ceil_key is not None and req_key > ceil_key:
                errors.append(_format_mismatch(label, family, req_ver, ceiling))  # type: ignore[arg-type]
                verneed_failures += 1
    checks["verneed"] = "PASS" if verneed_failures == 0 else f"FAIL ({verneed_failures} mismatch(es))"

    # 3. Runtime checks: ldd (loader trace mode, nothing runs) for every dynamic ELF and, for libraries, an RTLD_NOW
    #    load in a child process. Executables are never started. Every failure to run a check fails the artifact.
    if run_runtime_checks:
        _cdll = cdll_loader or _default_cdll_loader
        _ldd = ldd_runner or _default_ldd_runner

        if not meta.needed and ldd_runner is None:
            checks["ldd"] = "SKIP (static)"
        else:
            try:
                ldd_rc, ldd_out, ldd_err = _ldd(path)
            except subprocess.TimeoutExpired:
                errors.append(f"NATIVE_LOAD_FAILED: {label} ldd timed out after {PROBE_TIMEOUT_S:.0f} s")
                checks["ldd"] = "FAIL (timeout)"
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(f"NATIVE_LOAD_FAILED: {label} ldd could not run ({type(exc).__name__}: {exc})")
                checks["ldd"] = f"FAIL ({type(exc).__name__})"
            else:
                combined_ldd = (ldd_out + "\n" + ldd_err).strip()
                if "not a dynamic executable" in combined_ldd.lower() or "statically linked" in combined_ldd.lower():
                    checks["ldd"] = "SKIP (static)"
                else:
                    missing_libs, missing_vers = parse_ldd_output(combined_ldd)
                    for ver in missing_vers:
                        family, _, req = ver.partition("_")
                        host_v = host.ceiling_for(family) or "unknown"
                        msg = _format_mismatch(label, family, req, host_v)
                        if msg not in errors:
                            errors.append(msg)
                    for soname in missing_libs:
                        errors.append(
                            f"NATIVE_MISSING_DEP: {label} missing shared library {soname} "
                            ", install missing dependency or rebuild on box"
                        )
                    if ldd_rc != 0 and not missing_libs and not missing_vers:
                        last = combined_ldd.splitlines()[-1][:220] if combined_ldd else "no output"
                        errors.append(f"NATIVE_LOAD_FAILED: {label} dynamic loader failed (rc={ldd_rc}): {last}")
                    checks["ldd"] = "PASS" if (not missing_libs and not missing_vers and ldd_rc == 0) else "FAIL"

        if meta.kind == "library":
            try:
                _cdll(path)
                checks["cdll"] = "PASS (child process)"
            except subprocess.TimeoutExpired:
                errors.append(
                    f"NATIVE_LOAD_FAILED: {label} RTLD_NOW load timed out after {PROBE_TIMEOUT_S:.0f} s "
                    "(a constructor that does not return)"
                )
                checks["cdll"] = "FAIL (timeout)"
            except OSError as exc:
                detail = str(exc).strip()
                ver_match = _VERSION_NOT_FOUND_RE.search(detail)
                if ver_match:
                    tag = ver_match.group(1) or ver_match.group(2)
                    family, _, req = tag.partition("_")
                    host_v = host.ceiling_for(family) or "unknown"
                    msg = _format_mismatch(label, family, req, host_v)
                    if msg not in errors:
                        errors.append(msg)
                elif "cannot open shared object file" in detail.lower() or "no such file" in detail.lower():
                    errors.append(
                        f"NATIVE_MISSING_DEP: {label} failed ctypes.CDLL load ({detail}) "
                        ", install missing dependency or rebuild on box"
                    )
                else:
                    errors.append(
                        f"NATIVE_LOAD_FAILED: {label} failed ctypes.CDLL load ({detail}) "
                        ", rebuild on box or manylinux container"
                    )
                checks["cdll"] = f"FAIL ({detail[:160]})"
        elif meta.kind == "executable":
            checks["exec"] = "not started (ldd checks its loader)"

    return ArtifactResult(
        path=label,
        kind=meta.kind,
        ok=(len(errors) == 0),
        arch=meta.arch,
        needed=meta.needed,
        max_versions=meta.max_versions,
        errors=tuple(errors),
        checks=checks,
    )


def parse_env_sh(path: Path) -> dict[str, str]:
    """Extract ``VAR=VALUE`` assignments from a shell env file (e.g. ``native-<tip>/env.sh``)."""
    exports: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            body = line[len("export "):].strip()
            try:
                tokens = shlex.split(body)
            except ValueError:
                tokens = body.split()
            for tok in tokens:
                if "=" in tok:
                    name, val = tok.split("=", 1)
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and val and not val.startswith("$"):
                        exports[name] = val
            continue
        match = _EXPORT_LINE_RE.match(line)
        if not match:
            continue
        name, val = match.group(1), match.group(2)
        try:
            tokens = shlex.split(val)
            parsed = tokens[0] if tokens else ""
        except ValueError:
            parsed = val.strip().strip("'\"")
        if parsed and not parsed.startswith("$"):
            exports[name] = parsed
    return exports


def _scan_dir_for_elfs(directory: Path, *, recursive: bool = True) -> list[Path]:
    found: list[Path] = []
    if not directory.is_dir():
        return found
    if not recursive:
        try:
            for entry in sorted(directory.iterdir()):
                if entry.is_file() and is_elf_file(entry):
                    found.append(entry)
        except OSError:
            pass
        return found
    for root, dirs, files in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if d not in _CARGO_SKIP_DIRS)
        root_p = Path(root)
        for name in sorted(files):
            cand = root_p / name
            if is_elf_file(cand):
                found.append(cand)
    return found


def discover_targets(
    *,
    paths: Sequence[Path] = (),
    dirs: Sequence[Path] = (),
    env_files: Sequence[Path] = (),
    receipts: Sequence[Path] = (),
    tree: Path | None = None,
    check_env: bool = False,
    environ: dict[str, str] | None = None,
) -> tuple[list[Path], list[str]]:
    """Discover all staged ELF binaries & shared libraries to check.

    Returns ``(elf_paths, missing_artifact_errors)``.
    """
    candidates: list[Path] = []
    missing: list[str] = []

    def _add_path(p: Path, *, source: str = "", must_exist: bool = False) -> None:
        if p.is_dir():
            candidates.extend(_scan_dir_for_elfs(p, recursive=True))
        elif p.is_file():
            if is_elf_file(p):
                candidates.append(p)
        elif must_exist:
            missing.append(f"NATIVE_MISSING_ARTIFACT: {source or p} does not exist ({p})")

    for p in paths:
        _add_path(Path(p), source=str(p), must_exist=True)

    for d in dirs:
        candidates.extend(_scan_dir_for_elfs(Path(d), recursive=True))

    for env_file in env_files:
        env_path = Path(env_file)
        if not env_path.is_file():
            missing.append(f"NATIVE_MISSING_ARTIFACT: env.sh missing ({env_path})")
            continue
        for var, val in parse_env_sh(env_path).items():
            # Only path values name artifacts: a tipbuild env.sh also exports WOOF_TIPBUILD_KEY and
            # GPUWM_TIPBUILD_COMMIT (hex words), which read as missing relative paths and refused every set.
            if var.startswith("GPUWM_") and os.path.isabs(val):
                _add_path(Path(val), source=f"{var}={val} (from {env_path})", must_exist=True)

    for receipt_path in receipts:
        rp = Path(receipt_path)
        if not rp.is_file():
            missing.append(f"NATIVE_MISSING_ARTIFACT: receipt missing ({rp})")
            continue
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            missing.append(f"NATIVE_MISSING_ARTIFACT: unreadable receipt {rp}: {exc}")
            continue
        for row in data.get("artifacts") or ():
            ap = row.get("path")
            if ap:
                _add_path(Path(ap), source=f"{row.get('binary', 'artifact')}={ap}", must_exist=True)

    if check_env:
        env_map = os.environ if environ is None else environ
        for var, val in sorted(env_map.items()):
            if not var.startswith("GPUWM_") or not val:
                continue
            if os.pathsep in val and not Path(val).exists():
                continue
            # An ELF named by the environment is checked. A GPUWM_ value that names no file is not an artifact:
            # cache and lock folders (WOOF_FETCH_LOCK_ROOT, WOOF_SURFACE_OBS_CACHE, set by tests/conftest.py)
            # are made on first use, and refusing them stopped Stage 1 before any native was looked at.
            p = Path(val)
            if p.is_file() and is_elf_file(p):
                candidates.append(p)

    if tree is not None:
        root = Path(tree)
        # 1. Bridges staged for the recast-woof-rda wheel
        staged = root / "recast-woof-rda" / "recast_woof_native" / "bridges"
        if staged.is_dir():
            candidates.extend(_scan_dir_for_elfs(staged, recursive=False))
        # 2. Cargo release outputs under tools/*/target/release (and depth-2 workspaces; skip deps/build/incremental)
        tools_dir = root / "tools"
        if tools_dir.is_dir():
            try:
                for child in sorted(tools_dir.iterdir()):
                    if not child.is_dir():
                        continue
                    rel = child / "target" / "release"
                    if rel.is_dir():
                        candidates.extend(_scan_dir_for_elfs(rel, recursive=False))
                    try:
                        for sub in sorted(child.iterdir()):
                            sub_rel = sub / "target" / "release"
                            if sub.is_dir() and sub_rel.is_dir():
                                candidates.extend(_scan_dir_for_elfs(sub_rel, recursive=False))
                    except OSError:
                        pass
            except OSError:
                pass
        # 3. Top-level target/release if the checkout root is itself a Cargo workspace
        top_rel = root / "target" / "release"
        if top_rel.is_dir():
            candidates.extend(_scan_dir_for_elfs(top_rel, recursive=False))

    # Deduplicate by resolved path, preserving deterministic sorted order.
    dedup: dict[str, Path] = {}
    for p in candidates:
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        dedup.setdefault(key, p)
    return [dedup[k] for k in sorted(dedup)], missing


def verify_paths(
    elf_paths: Iterable[Path],
    *,
    host: HostAbi | None = None,
    missing_artifacts: Sequence[str] = (),
    require_nonempty: bool = False,
    run_runtime_checks: bool | None = None,
    max_workers: int = 8,
    cdll_loader: Callable[[Path], object] | None = None,
    ldd_runner: Callable[[Path], tuple[int, str, str]] | None = None,
) -> PreflightReport:
    """Check every ELF binary in ``elf_paths`` in parallel and return a ``PreflightReport``."""
    t0 = time.monotonic()
    resolved_host = host or detect_host_abi()
    targets = list(elf_paths)
    if run_runtime_checks is None:
        run_runtime_checks = sys.platform.startswith("linux") or any(
            fn is not None for fn in (cdll_loader, ldd_runner)
        )

    def _one(path: Path) -> ArtifactResult:
        return check_artifact(
            path,
            resolved_host,
            run_runtime_checks=bool(run_runtime_checks),
            cdll_loader=cdll_loader,
            ldd_runner=ldd_runner,
        )

    if len(targets) <= 1 or max_workers <= 1:
        results = [_one(p) for p in targets]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(targets))) as pool:
            results = list(pool.map(_one, targets))

    errors: list[str] = list(missing_artifacts)
    for res in results:
        errors.extend(res.errors)
    if require_nonempty and not targets and not errors:
        errors.append(
            "NATIVE_MISSING_ARTIFACT: zero Linux ELF native artifacts found "
            ", build natives on box or check staging paths"
        )

    elapsed = time.monotonic() - t0
    return PreflightReport(
        ok=(len(errors) == 0),
        host=resolved_host,
        artifacts=tuple(results),
        missing_artifacts=tuple(missing_artifacts),
        elapsed_s=elapsed,
        errors=tuple(errors),
    )


def run_preflight(
    *,
    paths: Sequence[Path] = (),
    dirs: Sequence[Path] = (),
    env_files: Sequence[Path] = (),
    receipts: Sequence[Path] = (),
    tree: Path | None = None,
    check_env: bool = False,
    environ: dict[str, str] | None = None,
    host: HostAbi | None = None,
    require_nonempty: bool = False,
    run_runtime_checks: bool | None = None,
    max_workers: int = 8,
    cdll_loader: Callable[[Path], object] | None = None,
    ldd_runner: Callable[[Path], tuple[int, str, str]] | None = None,
) -> PreflightReport:
    """Discover and verify all staged Linux native ELF artifacts."""
    targets, missing = discover_targets(
        paths=paths,
        dirs=dirs,
        env_files=env_files,
        receipts=receipts,
        tree=tree,
        check_env=check_env,
        environ=environ,
    )
    return verify_paths(
        targets,
        host=host,
        missing_artifacts=missing,
        require_nonempty=require_nonempty,
        run_runtime_checks=run_runtime_checks,
        max_workers=max_workers,
        cdll_loader=cdll_loader,
        ldd_runner=ldd_runner,
    )


def format_report(report: PreflightReport) -> str:
    """Render a concise human-readable summary of a ``PreflightReport``."""
    glibc_str = f"GLIBC_{report.host.glibc}" if report.host.glibc else "GLIBC_unknown"
    cxx_str = f", GLIBCXX_{report.host.glibcxx}" if report.host.glibcxx else ""
    if report.ok:
        return (
            f"native ABI preflight: PASS ({len(report.artifacts)} ELF artifact(s) verified "
            f"against host {report.host.arch} {glibc_str}{cxx_str} in {report.elapsed_s:.2f} s)"
        )
    lines = [
        f"native ABI preflight: FAIL ({len(report.errors)} problem(s) across "
        f"{len(report.artifacts)} ELF artifact(s), host {report.host.arch} {glibc_str}{cxx_str}, "
        f"{report.elapsed_s:.2f} s):",
    ]
    lines.extend(f"  {err}" for err in report.errors)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify staged Linux ELF natives against the target box's glibc/libstdc++ ABI before pytest starts."
    )
    parser.add_argument("paths", nargs="*", type=Path, help="explicit ELF binary/library paths or directories")
    parser.add_argument("--dir", dest="dirs", action="append", type=Path, default=[], help="directory to scan for ELF artifacts")
    parser.add_argument("--env-sh", dest="env_files", action="append", type=Path, default=[], help="native env.sh file to parse")
    parser.add_argument("--receipt", dest="receipts", action="append", type=Path, default=[], help="battery_natives receipt.json")
    parser.add_argument("--tree", type=Path, help="checkout root to scan (recast-woof-rda/recast_woof_native/bridges, tools/*/target/release)")
    parser.add_argument("--check-env", action="store_true", help="check staged GPUWM_* native paths in os.environ")
    parser.add_argument("--require-nonempty", action="store_true", help="fail if zero ELF artifacts are discovered")
    parser.add_argument("--static-only", action="store_true", help="run pure-Python ELF VERNEED/header checks only (skip ldd and the child CDLL load)")
    parser.add_argument("--host-glibc", help="override detected host GLIBC version (e.g. 2.39)")
    parser.add_argument("--host-glibcxx", help="override detected host GLIBCXX max version (e.g. 3.4.32)")
    parser.add_argument("--host-cxxabi", help="override detected host CXXABI max version (e.g. 1.3.15)")
    parser.add_argument("--host-gcc", help="override detected host libgcc_s GCC max version (e.g. 14.0.0); a family "
                        "not stated is read from this host, so state every family when checking for another machine")
    parser.add_argument("--host-arch", help="override detected host CPU architecture (e.g. x86_64)")
    parser.add_argument("--workers", type=int, default=8, help="parallel probe workers (default 8)")
    parser.add_argument("--json-out", type=Path, help="write structured JSON receipt to this path")
    args = parser.parse_args(argv)

    check_env = args.check_env or not (args.paths or args.dirs or args.env_files or args.receipts or args.tree)
    host = detect_host_abi(
        glibc_override=args.host_glibc,
        glibcxx_override=args.host_glibcxx,
        cxxabi_override=args.host_cxxabi,
        gcc_override=args.host_gcc,
        arch_override=args.host_arch,
    )
    report = run_preflight(
        paths=args.paths,
        dirs=args.dirs,
        env_files=args.env_files,
        receipts=args.receipts,
        tree=args.tree,
        check_env=check_env,
        host=host,
        require_nonempty=args.require_nonempty,
        run_runtime_checks=False if args.static_only else None,
        max_workers=max(1, args.workers),
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    stream = sys.stdout if report.ok else sys.stderr
    print(format_report(report), file=stream, flush=True)
    return 0 if report.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

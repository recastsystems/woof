# SPDX-License-Identifier: Apache-2.0
"""The card architectures each family of the regional adjoint's derivative kernels was proven on.

The same derivative kernel source has been right on one card architecture and
wrong on another (25 Nov 2026: a restrict-qualified view of an in-out array,
read back after the thread stored to it, came back stale on an RTX 4090, sm_89,
and right on sm_120).  So a family's checks hold for the architectures its card
gates ran on, and ``PROVEN.json`` says which, family by family
(``woof/ad/regional/families/<family>``): its ``proven_on`` list, and the
sha256 of every file that makes up its derivative kernels (the family's
handlers and kernel sources, generated and hand-written, the AD header they
compile against and the module that builds them in single precision) as they were when those gates ran.  Its
``single`` entry says the same of the single-precision build (``woof.ad.regional.precision``).  An entry may also say, per architecture, under
which CUDA majors (the NVRTC that compiles the kernels) its gates passed (``proven_with``); then a
major not listed gets the same one line an unmeasured architecture does.

:func:`require` prints one line for a family not measured on this card's
architecture (or CUDA major) and runs it; ``woof adjoint-test CASE`` is that
card's check, and ``--allow-unproven-arch`` is still accepted; ``session.attach()``
calls it for every family it loads except ``SEPARATELY_PROVEN`` ones, which the
configuration that runs them requires (the large-eddy family).  A family missing from the record is proven
on no architecture.  ``tests/test_ad_regional_proven.py`` fails when a recorded
file no longer has its sha256: a kernel changed after its proof must be proven
again on every listed architecture (``tools/ad/regional/record_proven.py
--family NAME --arch ...``) before it ships.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

__all__ = ["RECORD", "KERNEL_FILES_ROOT", "SEPARATELY_PROVEN", "OUTSIDE_FILES", "family_names", "kernel_files",
           "file_sha256",
           "proven_on", "single_proven_on", "proven_with", "kernels_not_proven", "nvrtc_major", "require",
           "require_single"]

RECORD = Path(__file__).with_name("PROVEN.json")
#: paths in the record are relative to this folder (woof/ad)
KERNEL_FILES_ROOT = Path(__file__).resolve().parents[1]
FAMILIES_DIR = KERNEL_FILES_ROOT / "regional" / "families"
#: what every family's kernels are built with: the AD header they compile against, and the module that makes the
#: single-precision build of each (and gives the double build its source unchanged)
SHARED_FILES = ("headers/ad_dual_rev.cuh", "regional/precision.py")
#: Files outside a family's folder that its derivative rules are built from, relative to woof/ad: hashed with the
#: family, so a change to one calls for the family's proof again.  ``smag_branches.py`` compiles the kernel that
#: takes the forward's binary32 Smagorinsky decisions which ``diff_lbc``'s tangent and reverse of
#: ``wrf_smag2d_km`` follow.
OUTSIDE_FILES = {"diff_lbc": ("regional/smag_branches.py",)}
#: Families only a particular configuration runs, proven on their own: ``session.attach`` does not
#: require them (the regional suite never launches them); the configuration that runs them does
#: (``session.require_proven_families``), and ``record_proven.py`` records one only when named
#: with ``--family``.  The large-eddy family (``les``): its record names where it is proven (none yet).
SEPARATELY_PROVEN = ("les",)


def family_names() -> list[str]:
    """Every family folder of the regional adjoint, sorted."""
    return sorted(p.name for p in FAMILIES_DIR.iterdir() if p.is_dir() and p.name != "__pycache__")


def kernel_files(family: str) -> list[str]:
    """The files a family's proof covers, relative to woof/ad, sorted: its handlers and kernel
    sources (.py, .cu, .cuh, .json), the AD header and its files outside the folder (``OUTSIDE_FILES``)."""
    out = [p.relative_to(KERNEL_FILES_ROOT).as_posix() for p in (FAMILIES_DIR / family).rglob("*")
           if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".json") and "__pycache__" not in p.parts]
    return sorted(out + list(SHARED_FILES) + list(OUTSIDE_FILES.get(family, ())))


def file_sha256(rel: str) -> str:
    return hashlib.sha256((KERNEL_FILES_ROOT / rel).read_bytes()).hexdigest()


def _record() -> dict:
    if not RECORD.exists():
        return {"families": {}}
    return json.loads(RECORD.read_text(encoding="utf-8"))


def proven_on(family: str) -> tuple[str, ...]:
    """The card architectures ``family``'s card gates passed on (``PROVEN.json``; none if unlisted)."""
    return tuple(_record().get("families", {}).get(family, {}).get("proven_on", ()))


def single_proven_on(family: str) -> tuple[str, ...]:
    """The card architectures ``family``'s single-precision gates (``--ad-grad-prec f32``) passed on."""
    return tuple(_record().get("families", {}).get(family, {}).get("single", {}).get("proven_on", ()))


def proven_with(family: str, arch: str) -> tuple[int, ...] | None:
    """The CUDA majors (the NVRTC that compiles the kernels) ``family``'s gates passed under on ``arch``,
    or None when the record does not say (the architecture alone is then the proof's key)."""
    ent = _record().get("families", {}).get(family, {})
    if "proven_with" not in ent:
        return None
    return tuple(int(m) for m in ent["proven_with"].get(arch, ()))


def kernels_not_proven(family: str, arch: str) -> dict:
    """{kernel: reason} for the kernels of ``family`` its record leaves out on ``arch`` (``kernels_not_proven``):
    the family is proven there for every configuration that does not launch one of them."""
    ent = _record().get("families", {}).get(family, {})
    return dict(ent.get("kernels_not_proven", {}).get(arch, {}))


def nvrtc_major() -> int:
    """The CUDA major of the NVRTC that compiles the derivative kernels in this process."""
    import cupy as cp
    return int(cp.cuda.nvrtc.getVersion()[0])


def require_single(families) -> None:
    """Note, once each, the ``families`` whose single-precision gates were not run on this card's architecture."""
    from woof.ad.kernels import card_arch, note_unmeasured_arch
    arch = card_arch()
    for fam in families:
        if arch not in single_proven_on(fam):
            note_unmeasured_arch(f"the regional adjoint's {fam} derivative kernels in single precision "
                                 "(--ad-grad-prec f32)", arch, single_proven_on(fam))


def require(families, *, allow_unproven_arch: bool = False) -> str:
    """Note, once each, the ``families`` whose checks were not measured on this card's architecture, or
    not under this install's CUDA major on it.  Nothing is refused: the records say where the checks ran
    (an NVRTC 12.9 miscompile seen once is gone: sm_89 and sm_120 are measured under CUDA 12), and
    ``woof adjoint-test CASE`` is the check for any other card or compiler.

    Returns this card's architecture (``woof.ad.kernels.require_proven``)."""
    from woof.ad.kernels import card_arch, note_unmeasured_arch, require_proven
    arch = card_arch()
    for fam in families:
        name = f"the regional adjoint's {fam} derivative kernels (woof.ad.regional)"
        require_proven(name, proven_on(fam), allow_unproven_arch=allow_unproven_arch)
        majors = proven_with(fam, arch)
        if majors is None or arch not in proven_on(fam):
            continue  # an unmeasured architecture has had its one line
        major = nvrtc_major()
        if major not in majors:
            note_unmeasured_arch(
                name, f"{arch} under CUDA {major}'s NVRTC",
                tuple(f"{arch} under CUDA {m}" for m in majors))
    return arch

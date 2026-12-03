# SPDX-License-Identifier: Apache-2.0
"""PyTorch beside woof: a refusal by name when PyTorch's CUDA build cannot share a process with CuPy's.

CuPy compiles woof's kernels with the NVRTC library the process has bound, and a
CUDA 13 CuPy (``cupy-cuda13x``) needs a CUDA 13 NVRTC (a CUDA 12 CuPy a CUDA 12
one): the kernels include that toolkit's headers.  Importing PyTorch loads
PyTorch's own NVRTC.  When PyTorch is a build for the other CUDA major, CuPy then
binds PyTorch's NVRTC, and every kernel compile fails deep inside a CUDA header
(seen 2026-11-25: PyTorch 2.10.0, a CUDA 12.8 build, beside cupy-cuda13x 14.2.0;
``woof run`` in that process stopped at 0 steps).  These checks turn that into
one plain message: which versions were found, and the install line that fixes it.

- :func:`refuse_torch_cuda_mismatch` compares the CUDA major PyTorch was built for
  with CuPy's.  ``import_torch=False`` reads both from the installed files (no
  PyTorch, no CuPy, no card): ``import woof.ad.torch`` runs it that way.
- :func:`refuse_mismatched_nvrtc` compares the NVRTC CuPy has bound with CuPy's
  CUDA major.  The kernel compiler's identity (``woof.kernel_aot.compiler_identity``)
  runs it whenever PyTorch is loaded in the process; without PyTorch nothing here runs.
- :func:`compiler_record` says which NVRTC builds the kernels in this process.
  PyTorch's CUDA 13 builds pin their own NVRTC through ``cuda-toolkit`` (2.14.1:
  13.0.88; 2.15.0: 13.2.86), pip installs one NVRTC per environment, and the
  kernels it builds give that NVRTC's bytes: a forecast is the released wheel's to
  the byte only with the NVRTC the released wheel was measured with.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys

__all__ = ["CudaPairingError", "compiler_record", "cuda_torch_line", "cupy_cuda_major", "fix_lines", "pairing_problem",
           "refuse_mismatched_nvrtc", "refuse_torch_cuda_mismatch", "torch_build"]

_CUPY_WHEELS = (("cupy-cuda13x", 13), ("cupy-cuda12x", 12), ("cupy-cuda11x", 11))
_TORCH_INDEX = {13: "https://download.pytorch.org/whl/cu130", 12: "https://download.pytorch.org/whl/cu128"}
_CHECKED = False


class CudaPairingError(RuntimeError):
    """PyTorch's CUDA build (or the NVRTC it brought) cannot build woof's kernels beside this CuPy."""


def _version(dist: str):
    from importlib import metadata
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def cupy_cuda_major():
    """``(major, "cupy-cudaNNx 14.2.0")`` from the installed CuPy wheel, else ``(None, None)``.

    Read from the installed metadata: CuPy is not imported.  A source build
    (``cupy``), or two CuPy wheels at once, gives ``None`` for the major.
    """
    found = [(major, f"{dist} {ver}") for dist, major in _CUPY_WHEELS if (ver := _version(dist))]
    if len(found) == 1:
        return found[0]
    if found:
        return None, " and ".join(label for _m, label in found)
    ver = _version("cupy")
    return None, (f"cupy {ver}" if ver else None)


def torch_build(import_torch: bool = False):
    """``(torch version, its CUDA build or None for a CPU build)``, or ``(None, None)`` without PyTorch.

    With ``import_torch=False`` and PyTorch not yet imported, both come from
    PyTorch's own ``torch/version.py``, read as text: PyTorch is not imported.
    """
    mod = sys.modules.get("torch")
    if mod is None and import_torch:
        try:
            import torch as mod
        except ImportError:
            return None, None
    if mod is not None and getattr(mod, "version", None) is not None:
        return str(mod.__version__), getattr(mod.version, "cuda", None)
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None, None
    if spec is None or not spec.submodule_search_locations:
        return None, None
    for folder in spec.submodule_search_locations:
        path = os.path.join(folder, "version.py")
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            continue
        ver = re.search(r"^__version__\s*(?::[^=]*)?=\s*['\"]([^'\"]+)['\"]", text, re.M)
        cuda = re.search(r"^cuda\s*(?::[^=]*)?=\s*(?:['\"]([^'\"]*)['\"]|None)", text, re.M)
        return (ver.group(1) if ver else _version("torch")), (cuda.group(1) if cuda and cuda.group(1) else None)
    return _version("torch"), None


def fix_lines(major, platform: str | None = None) -> list[str]:
    """The install lines that give a PyTorch and a CuPy for CUDA ``major`` in one environment."""
    windows = (platform or sys.platform) == "win32"
    if major not in _TORCH_INDEX:
        return ['pip install "recast-woof[gpu-cu13,regional-torch]"   (CUDA 13; Linux: PyPI\'s PyTorch builds from 2.11 are CUDA 13)',
                'pip install "recast-woof[gpu-cu12,regional-torch-cu12]" "torch<2.11"   (CUDA 12)']
    if windows:
        extra = "gpu-cu13,regional-torch" if major == 13 else "gpu-cu12,regional-torch-cu12"
        return [f"pip install --force-reinstall torch --index-url {_TORCH_INDEX[major]}   "
                f"(PyPI's PyTorch for Windows is a CPU build)",
                f'pip install "recast-woof[{extra}]"']
    if major == 13:
        return ['pip install "recast-woof[gpu-cu13,regional-torch]"   (PyPI\'s PyTorch builds from 2.11 are CUDA 13 builds)']
    return ['pip install "recast-woof[gpu-cu12,regional-torch-cu12]" "torch<2.11"   (PyPI\'s PyTorch builds up to 2.10 are '
            f'CUDA 12 builds; or a CUDA 12 build from {_TORCH_INDEX[12]})']


def cuda_torch_line(major) -> str:
    """The line that replaces a CPU-only PyTorch with a CUDA build for CuPy's CUDA ``major``."""
    return f"pip install --force-reinstall torch --index-url {_TORCH_INDEX.get(major, _TORCH_INDEX[13])}"


def pairing_problem(torch_version, torch_cuda, cupy_major, cupy_label, *, platform: str | None = None):
    """The refusal text when PyTorch's CUDA major differs from CuPy's, else ``None``."""
    if not torch_version or not torch_cuda or cupy_major is None:
        return None
    try:
        tmajor = int(str(torch_cuda).split(".")[0])
    except ValueError:
        return None
    if tmajor == cupy_major:
        return None
    lines = "\n    ".join(fix_lines(cupy_major, platform))
    return (f"PyTorch {torch_version} is a CUDA {torch_cuda} build, and CuPy ({cupy_label}) is a CUDA "
            f"{cupy_major} build.  Once PyTorch is loaded, CuPy compiles woof's kernels with PyTorch's "
            f"NVRTC {tmajor}, which cannot build them against the CUDA {cupy_major} headers, so no woof "
            f"kernel can compile in this process.  Install a matching pair:\n    {lines}")


def refuse_torch_cuda_mismatch(*, import_torch: bool = False, where: str = "the PyTorch front") -> None:
    """Raise :class:`CudaPairingError` when PyTorch and CuPy are builds for different CUDA majors."""
    tver, tcuda = torch_build(import_torch=import_torch)
    if tver is None:
        return
    major, label = cupy_cuda_major()
    text = pairing_problem(tver, tcuda, major, label)
    if text:
        raise CudaPairingError(f"{where}: {text}")


def _loaded_nvrtc():
    """``((major, minor), path)`` of the NVRTC CuPy has bound (loading it if it has not yet)."""
    from cupy.cuda import compiler
    version = tuple(int(v) for v in compiler._get_nvrtc_version())
    try:
        from woof.certify.compile_platform import nvrtc_library
        path = nvrtc_library().get("path") or ""
    except Exception:   # provenance only: never the reason a check fails
        path = ""
    return version, path


def _cupy_runtime_major():
    major, label = cupy_cuda_major()
    if major is not None:
        return major, label
    import cupy
    return int(cupy.cuda.runtime.runtimeGetVersion()) // 1000, label or f"cupy {cupy.__version__}"


def nvrtc_problem(nvrtc_version, nvrtc_path, cupy_major, cupy_label, torch_version=None, torch_cuda=None, *,
                  platform: str | None = None):
    """The refusal text when the bound NVRTC's major differs from CuPy's CUDA major, else ``None``."""
    if cupy_major is None or not nvrtc_version or int(nvrtc_version[0]) == int(cupy_major):
        return None
    got = ".".join(str(v) for v in nvrtc_version)
    where = f" ({nvrtc_path})" if nvrtc_path else ""
    blame = (f"  PyTorch {torch_version} (a CUDA {torch_cuda} build) is loaded in this process and brought "
             f"that NVRTC in." if torch_version and torch_cuda else
             "  PyTorch is loaded in this process." if torch_version else "")
    lines = "\n    ".join(fix_lines(cupy_major, platform))
    return (f"the NVRTC this process has loaded is {got}{where}, and CuPy ({cupy_label}) builds woof's "
            f"kernels for CUDA {cupy_major}: no woof kernel can compile with it.{blame}  Install a matching "
            f"pair:\n    {lines}")


def refuse_mismatched_nvrtc(*, where: str = "woof", force: bool = False) -> None:
    """Raise :class:`CudaPairingError` when CuPy has bound an NVRTC of another CUDA major.

    Runs only when PyTorch is loaded in the process (or ``force``): without
    PyTorch, nothing here runs and nothing is loaded.  Once it has passed
    with PyTorch loaded it does not run again: CuPy binds NVRTC once.
    """
    global _CHECKED
    if _CHECKED or not (force or "torch" in sys.modules):
        return
    version, path = _loaded_nvrtc()
    major, label = _cupy_runtime_major()
    tver, tcuda = torch_build() if "torch" in sys.modules else (None, None)
    text = nvrtc_problem(version, path, major, label, tver, tcuda)
    if text:
        raise CudaPairingError(f"{where}: {text}")
    _CHECKED = True


def compiler_record() -> dict:
    """Which NVRTC builds woof's kernels in this process, with the CuPy and PyTorch beside it.

    A forecast's bytes follow the NVRTC that compiled its kernels: record this
    beside any number compared with the released wheel.
    """
    out = {}
    try:
        version, path = _loaded_nvrtc()
        out["nvrtc"] = ".".join(str(v) for v in version)
        out["nvrtc_library"] = path
        try:
            from woof.certify.compile_platform import nvrtc_library
            out["nvrtc_library_sha256"] = nvrtc_library().get("sha256")
        except Exception:
            pass
    except Exception as error:   # provenance must never be able to break a run
        out["nvrtc"] = f"unavailable: {type(error).__name__}: {error}"
    for dist in ("nvidia-cuda-nvrtc", "nvidia-cuda-nvrtc-cu13", "nvidia-cuda-nvrtc-cu12"):
        ver = _version(dist)
        if ver:
            out.setdefault("nvrtc_packages", []).append(f"{dist}=={ver}")
    out["cupy"] = cupy_cuda_major()[1]
    tver, tcuda = torch_build()
    out["torch"] = tver
    out["torch_cuda"] = tcuda
    return out

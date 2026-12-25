"""``woof hex doctor``: what this install can actually reach, and what to run.

A wheel for this project is deliberately partial, and saying so is the
point.  The Python driver, the front doors and the tables ship in it.
The things that do the work do not:

* the Rust engines (``rw_mpas_init``, ``rw_mpas_convert``,
  ``rw_wrfbatch``) are built from the woof ``tools/rustwx`` workspace
  and staged onto a machine -- ``woof fetch-bridges`` is the one
  command that does it;
* the CUDA lane needs a CuPy wheel whose CUDA major the box's driver
  serves (CUDA 12 or 13; the GPU doors refuse a runtime below 12000), and
  no pip extra can check what the driver actually serves, so this module
  reads it and says;
* the card itself: every architecture this install's NVRTC compiles for
  runs, anchored or not, and this module names the card, its compute
  capability and its anchor status, or the one refusal a card can meet;
* the meshes and their static fields are external assets with no fetch
  path in this distribution;
* the forecast runs on the installed woof's sixteen pinned seam files,
  which every engine from 2.5.8 carries in site-packages (measured
  2026-08-28 against the wheel PyPI serves: checked=16, matched=16,
  moved=(), absent=()); an older engine lacks ``docs/mpas-seam.md`` and
  cannot satisfy the pin on its own.

Every one of those is a place a fresh install meets a wall.  This module
exists so the wall has a sign on it: each gap prints THE command that
closes it, on this platform, spelled as it is typed.  A bare
``ImportError`` three commands later is the failure mode being replaced.

Statuses.  ``verified`` means the deep check ran and passed -- the module
imported in a short-lived subprocess, the binary was found on a named
rung.  ``present`` is for what can only be checked by existence.
``missing`` is a gap, and a gap always carries a remedy.  ``info`` is
context that is never a gap.

The report opens with one line, READY, ONE STEP LEFT or NOT READY, and the
command to type next; ``--explain`` prints every finding with its evidence
and its whole remedy.

Exit status is 1 when any REQUIRED finding is missing, 0 otherwise.
Required means: a forecast cannot run here.  Every declared Python
dependency inside its range, woof, the Rust engines, CuPy and a card its
runtime can use are required; a machine meant to have no card says so with
``WOOF_HEX_NO_LOCAL_GPU=1``, and then the CUDA findings are not.  Data a
first run downloads for itself, and geography that was never fetched, do
not fail the process: the second is the one step left.

THE BREAKAGE THE SECOND CLAUSE PREVENTS, measured on a real install on
2026-08-27 (``evidence/userwalk-20260827/``): ``pip install recast-woof``
resolved gpuwm 2.5.7, whose bytes the seam pin refuses; the forecast door
then stopped with two SHA-256 digests and no version number, and THIS
REPORT said ``Every check passed`` and exited 0 -- because its woof line
compared a version against a floor and never looked at a byte.  Fifteen of
the sixteen pinned paths are inside site-packages, so the drift was
visible here, at install time, without a card and without a checkout.
Nothing looked.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from . import DISTRIBUTION_NAME
from . import engines
from . import cards


#: How long a single import probe may take before it is called wedged.
_PROBE_TIMEOUT_S = 90

VERIFIED = "verified"
PRESENT = "present"
MISSING = "missing"
INFO = "info"
#: Works, but slower than it should: never blocking, never "Every check passed".
WARN = "warn"


@dataclass
class Finding:
    """One checked thing: what it is, what was found, what to run."""

    subject: str
    status: str
    detail: str
    #: Commands that close the gap.  Every line is a command as typed or a
    #: ``#`` comment -- never prose fused onto a command.
    remedy: str = ""
    #: Whether a gap here closes every front door.
    required: bool = False
    evidence: dict[str, object] = field(default_factory=dict)
    #: Its line in the short report.  A finding without one is counted there, unless it is a gap or a warning.
    brief: str = ""
    #: A step of the README a good install still has ahead of it: no fault, and not ready either.
    next_step: bool = False

    def commands(self) -> list[str]:
        """The commands of the remedy, in the order to type them; what follows a "# or" line is another way."""
        found = []
        for line in (self.remedy or "").splitlines():
            line = line.strip()
            if found and line.startswith("# or"):
                break
            if line and not line.startswith("#"):
                found.append(line)
        return found

    def as_dict(self) -> dict[str, object]:
        return {
            "subject": self.subject,
            "status": self.status,
            "detail": self.detail,
            "remedy": self.remedy,
            "required": self.required,
            "next_step": self.next_step,
            "evidence": self.evidence,
        }


# ---------------------------------------------------------------------------
# probes
# ---------------------------------------------------------------------------
def _import_probe(module: str) -> tuple[bool, str]:
    """Import ``module`` in a short-lived subprocess and read its version.

    A subprocess rather than an import here for two reasons that have
    both been measured on this stack: a broken native dependency (a
    netCDF4 or CuPy whose shared libraries do not load) can take the
    interpreter down rather than raise, and a partially initialised
    module poisons every later check in the same process.  The report
    must survive the thing it is reporting on.
    """

    code = (
        "import importlib, json, sys\n"
        f"m = importlib.import_module({module!r})\n"
        "print(json.dumps({'version': getattr(m, '__version__', None),"
        " 'file': getattr(m, '__file__', None)}))\n"
    )
    try:
        probe = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_PROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return False, f"the import probe could not run: {error}"
    if probe.returncode != 0:
        tail = (probe.stderr or "").strip().splitlines()
        return False, tail[-1] if tail else f"import exited {probe.returncode}"
    try:
        facts = json.loads(probe.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return True, "imported (version not reported)"
    version = facts.get("version") or "version not reported"
    return True, f"imported, {version}"


def _distribution_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as distribution_version

    try:
        return distribution_version(name)
    except PackageNotFoundError:
        return None


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------
def check_interpreter() -> list[Finding]:
    from . import __version__

    return [
        Finding(
            subject="distribution",
            status=INFO,
            detail=f"{DISTRIBUTION_NAME} {__version__}",
            brief=f"{DISTRIBUTION_NAME} {__version__}, "
                  f"Python {platform.python_version()}",
            evidence={
                "import_package": __package__ or "woof.hex",
                "location": str(Path(__file__).resolve().parent),
            },
        ),
        Finding(
            subject="interpreter",
            status=INFO,
            detail=(
                f"Python {platform.python_version()} on "
                f"{platform.system()} {platform.machine()}"
            ),
            evidence={"executable": sys.executable},
        ),
    ]


#: Module, the distribution that installs it, and what it does here: every base requirement of this package but woof,
#: which :func:`check_physics_seam` judges.  THE BREAKAGE (0.7.13): psutil, numcodecs and rapidgzip were declared and
#: not checked, so an install without one passed and its first forecast stopped on the import.
_REQUIRED_MODULES = (
    ("numpy", "numpy", "arrays"),
    ("netCDF4", "netCDF4", "reads and writes every mesh, static and history file"),
    ("scipy", "scipy", "the regridder's spatial index"),
    ("psutil", "psutil", "host memory and process checks before a run"),
    ("numcodecs", "numcodecs", "reads the ERA5 climatology"),
    ("rapidgzip", "rapidgzip", "unpacks the downloads"),
)


def _declared(extra: str = "") -> dict[str, object]:
    """Distribution -> the requirement this install's metadata declares for it, with the ``extra`` when one is named.

    Empty where the package has no metadata (a source checkout) or no requirement parser is installed."""

    from importlib import metadata

    try:
        from packaging.requirements import Requirement
        rows = [Requirement(line) for line in metadata.requires(DISTRIBUTION_NAME) or ()]
        return {row.name.lower(): row for row in rows
                if (row.marker.evaluate({"extra": extra}) if row.marker else not extra)}
    except Exception:  # noqa: BLE001 - unread metadata judges nothing
        return {}


def _outside(row: object, version: str | None) -> bool:
    """Whether ``version`` lies outside the range ``row`` declares."""

    if row is None or not version:
        return False
    try:
        return not row.specifier.contains(version, prereleases=True)
    except Exception:  # noqa: BLE001 - a version string that cannot be ordered is not judged
        return False


def check_python_dependencies() -> list[Finding]:
    findings: list[Finding] = []
    declared = _declared()
    for module, distribution, why in _REQUIRED_MODULES:
        ok, detail = _import_probe(module)
        row = declared.get(distribution.lower())
        version = _distribution_version(distribution)
        wanted = f"{distribution}{row.specifier}" if row is not None else distribution
        if ok and _outside(row, version):
            ok, detail = False, f"{distribution} {version} is installed; this release needs {wanted}"
        findings.append(
            Finding(
                subject=f"{module} ({why})",
                status=VERIFIED if ok else MISSING,
                detail=detail,
                remedy="" if ok else f'  pip install "{wanted}"',
                required=True,
            )
        )
    return findings


def check_gpu_packages() -> list[Finding]:
    """The installed CUDA packages against the ranges the matching pip extra declares.

    THE BREAKAGE (0.7.13): a CuPy or an NVRTC outside its range passed, and the forecast stopped or compiled every
    kernel."""

    wrong = []
    for wheel in _installed_cupy_wheels():
        extra = {"cupy-cuda12x": "gpu-cu12", "cupy-cuda13x": "gpu-cu13"}.get(wheel)
        for name, row in (_declared(extra) if extra else {}).items():
            version = _distribution_version(name)
            if name != DISTRIBUTION_NAME and _outside(row, version):
                wrong.append((f"{row.name}{row.specifier}", version))
    if not wrong:
        return []
    return [Finding(
        subject="CUDA package versions", status=MISSING,
        detail="; ".join(f"{version} is installed, this release needs {wanted}" for wanted, version in wrong),
        remedy="  pip install " + " ".join(f'"{wanted}"' for wanted, _ in wrong),
        required=not _no_local_gpu())]


#: CUDA major -> the pip extra that installs its CuPy wheel.  The same table
#: ``woof.doctor`` carries, and deliberately the same: a user who runs both
#: doctors on one box must not be told two different things.
_GPU_EXTRA_BY_MAJOR = {12: "gpu-cu12", 13: "gpu-cu13"}


def cuda_runtime_floor() -> int | None:
    """The CUDA runtime version every GPU door here requires, READ not restated.

    Taken off :func:`woof.hex.cuda_backend.runtime.require_cuda`'s own
    default, because that function is the thing that refuses and a second
    copy of the number in this file is a second thing to keep true.  The
    number this reads is the one the refusal quotes.

    ``None`` when the port's own CUDA module cannot be imported at all,
    which is a broken install rather than a missing card; the caller says so
    rather than guessing a floor.
    """

    try:
        from inspect import signature

        from .cuda_backend.runtime import require_cuda

        default = signature(require_cuda).parameters["min_runtime_version"].default
        return int(default)
    except Exception:  # pragma: no cover - a broken install
        return None


def _driver_library_names() -> tuple[str, ...]:
    """The CUDA driver library this platform would load, by name."""

    if sys.platform == "win32":
        return ("nvcuda.dll",)
    if sys.platform == "darwin":
        return ()
    return ("libcuda.so.1", "libcuda.so")


def _no_local_gpu() -> bool:
    for variable in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU"):
        if os.environ.get(variable, "") not in ("", "0"):
            return True
    return False


def _driver_cuda_major() -> int | None:
    """The CUDA major this box's DRIVER serves, or ``None`` if unknown.

    Read with ``ctypes`` straight off the driver library rather than through
    CuPy, because the case that needs the answer most is the box that has NO
    CuPy yet -- which is exactly where every CuPy-based probe is by
    definition unavailable.  ``cuDriverGetVersion`` is the one entry point
    that answers without ``cuInit``: no context, no device opened, nothing
    that could disturb a card another process is holding.  It is still
    driver contact, so the no-local-GPU declaration suppresses it.

    Ported from ``woof.doctor._driver_cuda_major``, which had already
    solved this on the same boxes.  Every failure is a ``None``: a machine
    with no NVIDIA driver is the ordinary case here, not an error.
    """

    if _no_local_gpu():
        return None
    for name in _driver_library_names():
        try:
            library = ctypes.CDLL(name)
            version = ctypes.c_int(0)
            if library.cuDriverGetVersion(ctypes.byref(version)) != 0:
                continue
        except (OSError, AttributeError, ValueError):
            continue
        if version.value > 0:
            return version.value // 1000
    return None


def _cupy_runtime_probe() -> dict[str, object] | None:
    """CuPy's CUDA RUNTIME version and wheel name, in a short-lived process.

    Separate from :func:`_import_probe` because importing cleanly is the
    thing that misled everybody: a CuPy built for the wrong CUDA major
    imports, reports a version, allocates, and runs cuBLAS.  What tells the
    two apart is ``runtimeGetVersion``, and nothing was reading it.

    A subprocess for the same reason every probe here uses one -- a CuPy
    whose shared libraries do not load takes the interpreter down rather
    than raising.
    """

    code = (
        "import json, sys\n"
        "out = {}\n"
        "try:\n"
        "    import cupy\n"
        "    out['cupy_version'] = getattr(cupy, '__version__', None)\n"
        "    out['runtime_version'] = int(cupy.cuda.runtime.runtimeGetVersion())\n"
        "except Exception as error:\n"
        "    out['error'] = f'{type(error).__name__}: {error}'\n"
        "sys.stdout.write(json.dumps(out))\n"
    )
    try:
        probe = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_PROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        document = json.loads((probe.stdout or "").strip() or "{}")
    except json.JSONDecodeError:
        return None
    return document if isinstance(document, dict) else None


def _installed_cupy_wheels() -> list[str]:
    """Every installed CuPy distribution, by the name pip would uninstall."""

    from importlib import metadata

    names: list[str] = []
    try:
        distributions = list(metadata.distributions())
    except Exception:  # pragma: no cover - depends on the environment
        return names
    for distribution in distributions:
        try:
            name = distribution.metadata["Name"]
        except Exception:  # pragma: no cover - a malformed dist-info
            continue
        if name and str(name).lower().startswith("cupy-"):
            names.append(str(name).lower())
    return sorted(set(names))


def _amd_backend() -> bool:
    """Whether WOOF_BACKEND asks for the experimental AMD backend.

    THE BREAKAGE (0.7.13): without woof this question was an import error, and the health check itself crashed on the
    install it was there to explain."""

    if os.environ.get('WOOF_BACKEND') == 'hip-nvidia':
        return True
    try:
        from woof.gpu_smi import is_amd
    except ImportError:
        return False
    return is_amd()


def check_gpu_runtime() -> list[Finding]:
    """The CUDA runtime a forecast needs: a gap in it is required unless this machine is declared to have no card.

    THE BREAKAGE (0.7.13): an install with no CuPy at all, or no card, printed its gap and still exited 0 with "Every
    required check passed"."""

    findings = _gpu_runtime_findings()
    for finding in findings:
        if finding.status == MISSING:
            finding.required = not _no_local_gpu()
    return findings


#: The install line of the AMD backend (docs/amd-backend.md): both packages with their ROCm extra.
_ROCM_INSTALL = "python -m pip install 'recast-woof[rocm]'"
#: The ROCm development tools, whose hipcc compiles every kernel of an AMD run.
_ROCM_TOOLS = ("# install the ROCm 7 development tools (hipcc, the HIP runtime and its libraries), then put hipcc on PATH\n"
               "export PATH=/opt/rocm/bin:$PATH")


def _amd_failure(report: dict) -> tuple[str, str]:
    """The first AMD check that failed, in plain words, and the install step that closes it.

    THE BREAKAGE THIS PREVENTS (0.7.13): ``woof hex doctor --backend amd`` printed "MISSING HIP runtime:
    Experimental AMD; ROCm None; gfx None; wave None; kernel smoke False" with the remedy
    ``woof hex doctor --backend amd``, the command that had just failed, and never showed the ROCm extra or the
    ROCm tools."""

    checks = [row for row in (report.get("checks") or ()) if isinstance(row, dict)]
    failed = next((row for row in checks if not row.get("ok")), None)
    if failed is None:
        return "no check reported its failure", f"{_ROCM_INSTALL}\n{_ROCM_TOOLS}"
    name = str(failed.get("name") or "a check")
    error = str(failed.get("error") or "")
    said = f"{name} failed: {error}" if error else f"{name} failed"
    lowered = error.lower()
    if "hipcc" in lowered or name == "compiler":
        return said, _ROCM_TOOLS
    if name in ("backend", "ROCm selection", "Rust driver ABI") or "cupy" in lowered:
        # A CUDA-built CuPy beside the ROCm one is the usual cause: it has to go first, or it stays the one imported.
        cuda_wheels = [wheel for wheel in _installed_cupy_wheels() if "rocm" not in wheel]
        remove = f"python -m pip uninstall -y {' '.join(cuda_wheels)}\n" if cuda_wheels else ""
        return said, f"{remove}{_ROCM_INSTALL}\n{_ROCM_TOOLS}"
    if name == "device" or "no gpus" in lowered:
        return said, ("# no AMD card is visible: install the ROCm driver (amdgpu) and check that rocm-smi lists the card\n"
                      "rocm-smi")
    if name in ("BLAS", "FFT", "RNG"):
        return said, "# install ROCm's math libraries (rocBLAS, hipBLAS, rocFFT, hipFFT, rocRAND) with the ROCm 7 tools"
    return said, f"{_ROCM_INSTALL}\n{_ROCM_TOOLS}"


def _gpu_runtime_findings() -> list[Finding]:
    if _amd_backend():
        try:
            from woof.hip_doctor import run
            report = run()
        except Exception as error:  # an engine without the AMD checks, or a CuPy that does not import
            report = {"ok": False, "rocm_version": None, "gfx_target": None, "wave_size": None, "kernel_smoke": False,
                      "checks": [{"name": "backend", "ok": False, "error": f"{type(error).__name__}: {error}"}]}
        state = (f"ROCm {report.get('rocm_version')}; gfx {report.get('gfx_target')}; wave {report.get('wave_size')}; "
                 f"kernel smoke {report.get('kernel_smoke')}")
        if report.get("ok"):
            return [Finding('HIP runtime', VERIFIED, f"Experimental AMD; {state}", required=True, evidence=report)]
        said, remedy = _amd_failure(report)
        return [Finding('HIP runtime', MISSING, f"Experimental AMD: {said} ({state})", remedy, required=True,
                        evidence=report, brief=f"AMD backend: {said}")]
    """CuPy, and the CUDA major this distribution's own runtime floor requires.

    THE DEFECT THIS REPLACES, and it is worth stating because it cost a
    measured cross-machine walk (``evidence/xmachine-20260827`` section 5,
    ``evidence/userwalk-20260827`` section 4.2).  The old check asked one
    question -- does ``import cupy`` work -- and printed a remedy naming both
    extras with a comment telling the user to match their driver's CUDA
    major.  ``render``'s compact view, which is what ``doctor`` prints by
    default, filters comment lines out and keeps the FIRST command, so the
    one line a user actually saw was ``pip install "recast-woof[gpu-cu12]"``.
    Under the 13000 floor of the time, that installed a CuPy every GPU door
    refused: ``cuda.runtime_version=12090 < required 13000``.  Doctor then
    reported ``verified`` on that same CuPy, because it imported.

    So this check reads three things instead of one: the runtime floor
    ``require_cuda`` will enforce, the CUDA major the DRIVER serves, and --
    when a CuPy is installed -- the CUDA runtime that CuPy actually carries.
    A CuPy the floor refuses is reported as a GAP with the exact refusal the
    forecast door would raise, before a card is ever opened, which is the
    difference between failing early by name and failing at the first real
    device call.

    THE SECOND DEFECT, measured on an RTX PRO 6000 whose driver serves CUDA
    12.8: ``[gpu]`` then installed cupy-cuda13x, which imports and reports
    runtime 13020 -- above the floor -- so this check said ``verified`` and
    doctor printed "Every check passed", while every device call on that box
    stopped with ``cudaErrorInsufficientDriver``.  A CuPy whose CUDA major is
    newer than the driver's is now a GAP naming that error, and every remedy
    names the extra for the major the driver serves.
    """

    floor = cuda_runtime_floor()
    floor_major = None if floor is None else floor // 1000
    box_major = _driver_cuda_major()
    # The extra for the major this driver serves; with the driver unread, the
    # `gpu` alias, whose CUDA 12 wheel opens a card on a CUDA 12 or 13 driver.
    if (
        box_major is not None
        and floor_major is not None
        and box_major >= floor_major
        and box_major in _GPU_EXTRA_BY_MAJOR
    ):
        matching = _GPU_EXTRA_BY_MAJOR[box_major]
    else:
        matching = "gpu"
    evidence: dict[str, object] = {
        "required_runtime_version": "unreadable" if floor is None else floor,
        "driver_cuda_major": "unknown" if box_major is None else box_major,
    }

    # THE BREAKAGE THIS PREVENTS (0.6.0, a fresh install from the published files, one RTX 5090, a
    # fresh Python 3.14 venv): `pip install "recast-woof[gpu]"` and then `pip install "recast-woof[ad]"` left cupy-cuda12x AND
    # cupy-cuda13x installed.  CuPy then warned on every command that it "may not function correctly because
    # multiple CuPy packages are installed", import order picked the one that ran, and this check printed OK.
    # pip cannot remove one wheel by installing another, so two CuPy packages are a required gap whose one
    # command removes both and installs one extra.
    installed = _installed_cupy_wheels()
    if len(installed) > 1:
        evidence["installed_cupy_distributions"] = ", ".join(installed)
        # [ad] needs Python 3.14 and a CUDA 13 driver; without both, the forecast extra.
        derivative = sys.version_info >= (3, 14) and (box_major is None or box_major >= 13)
        extra = "ad" if derivative else matching
        return [
            Finding(
                subject="cupy (the CUDA lane)",
                status=MISSING,
                detail=(
                    f"{len(installed)} CuPy packages are installed ({', '.join(installed)}); CuPy may not work "
                    f"with more than one, and import order, not intent, picks the one that runs"
                ),
                remedy=(
                    "  # one environment holds ONE CuPy package.  [ad] (the derivative commands, on a CUDA 13\n"
                    "  # driver) and [gpu] (forecasts) each bring their own, and pip removes\n"
                    "  # neither when the other is installed: remove both, then install one extra\n"
                    f'  pip uninstall -y {" ".join(installed)} && pip install "{DISTRIBUTION_NAME}[{extra}]"\n'
                    + (f'  # for forecasts only: pip uninstall -y {" ".join(installed)} && '
                       f'pip install "{DISTRIBUTION_NAME}[{matching}]"' if derivative else
                       "  # the derivative commands need Python 3.14, a CUDA 13 driver and the [ad] extra "
                       "in an environment of their own")
                ),
                required=True,
                evidence=evidence,
            )
        ]

    ok, detail = _import_probe("cupy")
    if not ok:
        if floor is None:
            return [
                Finding(
                    subject="cupy (the CUDA lane)",
                    status=MISSING,
                    detail=detail,
                    remedy=(
                        "  # this install could not import its own CUDA runtime\n"
                        "  # module, so the required CUDA major is unreadable\n"
                        f'  pip install --force-reinstall "{DISTRIBUTION_NAME}"'
                    ),
                    evidence=evidence,
                )
            ]
        if box_major is not None and box_major < floor_major:
            return [
                Finding(
                    subject="cupy (the CUDA lane)",
                    status=MISSING,
                    detail=(
                        f"this box's driver serves CUDA {box_major} and every "
                        f"GPU door here requires runtime {floor}: no CuPy "
                        f"wheel closes that. "
                    )
                    + detail,
                    remedy=(
                        f"  # NOT a pip problem.  cupy-cuda{floor_major}x needs a "
                        f"driver serving\n"
                        f"  # CUDA {floor_major}; this one serves CUDA {box_major}.  "
                        f"Update the NVIDIA driver,\n"
                        f"  # or run the CUDA lane on a machine that has one.  "
                        f"Installing\n"
                        f"  # cupy-cuda{box_major}x instead would import, probe "
                        f"clean, and then be\n"
                        f"  # refused by name: cuda.runtime_version < required "
                        f"{floor}."
                    ),
                    evidence=evidence,
                )
            ]
        install = f'  pip install "{DISTRIBUTION_NAME}[{matching}]"'
        if box_major is not None:
            why = (
                f"  # this box's driver serves CUDA {box_major}, so the CUDA-"
                f"{box_major} wheel\n"
            )
        else:
            why = (
                "  # the driver's CUDA major was not read; the CUDA 12 wheel "
                "runs on a\n  # CUDA 12 or CUDA 13 driver\n"
            )
        return [
            Finding(
                subject="cupy (the CUDA lane)",
                status=MISSING,
                detail=detail,
                remedy=why + install,
                evidence=evidence,
            )
        ]

    probe = _cupy_runtime_probe() or {}
    runtime = probe.get("runtime_version")
    evidence["cupy_runtime_version"] = (
        "unreadable" if not isinstance(runtime, int) else runtime
    )
    if floor is None or not isinstance(runtime, int):
        return [
            Finding(
                subject="cupy (the CUDA lane)",
                status=PRESENT,
                detail=detail,
                evidence=evidence,
            )
        ]
    if runtime < floor:
        wheels = _installed_cupy_wheels()
        evidence["installed_cupy_distributions"] = ", ".join(wheels) or "unknown"
        removal = (
            f"  pip uninstall -y {' '.join(wheels)}"
            if wheels
            else f"  pip uninstall -y cupy-cuda{runtime // 1000}x"
        )
        return [
            Finding(
                subject="cupy (the CUDA lane)",
                status=MISSING,
                detail=(
                    f"cupy imports but carries CUDA runtime {runtime}; every "
                    f"GPU door here refuses below {floor}"
                ),
                remedy=(
                    f"  # the forecast door will raise, by name:\n"
                    f"  #   CudaRefusal: cuda.runtime_version={runtime} < "
                    f"required {floor}\n"
                    f"  # remove the wrong-major wheel FIRST -- pip will leave "
                    f"both\n"
                    f"  # installed and import order, not intent, picks the "
                    f"winner\n"
                    f"{removal}\n"
                    f'  pip install "{DISTRIBUTION_NAME}[{matching}]"'
                ),
                evidence=evidence,
            )
        ]
    if box_major is not None and runtime // 1000 > box_major:
        wheels = _installed_cupy_wheels()
        evidence["installed_cupy_distributions"] = ", ".join(wheels) or "unknown"
        removal = (
            f"  pip uninstall -y {' '.join(wheels)}"
            if wheels
            else f"  pip uninstall -y cupy-cuda{runtime // 1000}x"
        )
        return [
            Finding(
                subject="cupy (the CUDA lane)",
                status=MISSING,
                detail=(
                    f"cupy imports but carries CUDA runtime {runtime}, and this "
                    f"box's driver serves CUDA {box_major}: every device call "
                    f"stops with cudaErrorInsufficientDriver"
                ),
                remedy=(
                    f"  # the wheel's CUDA major is newer than the driver's; "
                    f"install the\n"
                    f"  # wheel for CUDA {box_major}, removing this one FIRST -- "
                    f"pip leaves both\n"
                    f"  # installed and import order, not intent, picks the "
                    f"winner\n"
                    f"{removal}\n"
                    f'  pip install "{DISTRIBUTION_NAME}[{matching}]"'
                ),
                evidence=evidence,
            )
        ]
    return [
        Finding(
            subject="cupy (the CUDA lane)",
            status=VERIFIED,
            detail=f"{detail}; CUDA runtime {runtime}, at or above {floor}",
            brief=f"{detail}, CUDA runtime {runtime}",
            evidence=evidence,
        )
    ]


_REINSTALL = f"pip install --force-reinstall --no-deps {DISTRIBUTION_NAME}"

_ARCHITECTURE_SUBJECT = "GPU architecture (the card and NVRTC)"


def _card_probe() -> dict[str, object] | None:
    """The card's name and compute capability, and NVRTC's target list.

    Read in a short-lived process, for the reason every probe here uses
    one.  It reads device 0's properties and asks NVRTC which targets it
    generates code for, through the same function the forecast door asks
    (``arch_admission.nvrtc_target_archs``).  It compiles nothing and
    launches nothing.  ``None`` when the probe itself could not run.
    """

    code = (
        "import json, sys\n"
        "out = {}\n"
        "try:\n"
        "    import cupy\n"
        "    out['cupy'] = str(getattr(cupy, '__version__', 'version unknown'))\n"
        "    if cupy.cuda.runtime.is_hip:\n"
        "        raise RuntimeError('CUDA is the default; select --backend amd for experimental ROCm checks')\n"
        "    out['device_count'] = int(cupy.cuda.runtime.getDeviceCount())\n"
        "    if out['device_count'] > 0:\n"
        "        p = cupy.cuda.runtime.getDeviceProperties(0)\n"
        "        name = p['name']\n"
        "        if isinstance(name, bytes):\n"
        "            name = name.decode('utf-8', 'replace')\n"
        "        out['name'] = str(name)\n"
        "        out['compute'] = [int(p['major']), int(p['minor'])]\n"
        "except Exception as error:\n"
        "    out['error'] = f'{type(error).__name__}: {error}'\n"
        "if 'compute' in out:\n"
        "    try:\n"
        f"        from {__package__}.cuda_backend.arch_admission import nvrtc_target_archs\n"
        "        out['nvrtc_targets'] = list(nvrtc_target_archs())\n"
        "    except Exception as error:\n"
        "        out['nvrtc_error'] = f'{type(error).__name__}: {error}'\n"
        "sys.stdout.write(json.dumps(out))\n"
    )
    try:
        probe = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_PROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        document = json.loads((probe.stdout or "").strip() or "{}")
    except json.JSONDecodeError:
        return None
    return document if isinstance(document, dict) else None


def check_gpu_architecture() -> list[Finding]:
    """The card: its name, compute capability and anchor status.

    Every architecture NVRTC can compile the kernels for runs this port by
    default (:mod:`woof.hex.cuda_backend.arch_admission`).  So an unanchored
    card is never a gap here: it is reported with its status, as the
    forecast door prints it and every receipt records it.  The one gap is
    the forecast door's own NVRTC refusal, a card whose target this
    install's NVRTC does not list (or an NVRTC that cannot be asked at all),
    because on it no kernel could be built.  A card that cannot be read at
    all is context, not a gap: the CuPy finding above says why.
    """

    if _amd_backend():
        return []  # The HIP runtime finding includes gfx target and wave size.
    from .cuda_backend.arch_admission import architecture_status, nvrtc_refusal

    if _no_local_gpu():
        return [
            Finding(
                subject=_ARCHITECTURE_SUBJECT,
                status=INFO,
                detail=(
                    "not read: this box declares that no GPU work happens on "
                    "it (WOOF_HEX_NO_LOCAL_GPU / GPUWM_NO_LOCAL_GPU)"
                ),
            )
        ]
    probe = _card_probe()
    if probe is None or "compute" not in probe:
        if probe is None:
            return [Finding(subject=_ARCHITECTURE_SUBJECT, status=WARN,
                            detail="the check of the card did not finish; run woof hex doctor again when the machine "
                                   "is less busy")]
        if "cupy" not in probe:
            return [Finding(subject=_ARCHITECTURE_SUBJECT, status=INFO, evidence=dict(probe),
                            detail="not read: it is read through CuPy, whose own finding is above")]
        why = str(probe.get("error") or "no CUDA device is visible to this process")
        hidden = os.environ.get("CUDA_VISIBLE_DEVICES")
        listed = cards.installed_cards()
        if listed and hidden is not None:
            remedy = (f"  # CUDA_VISIBLE_DEVICES={hidden!r} hides the {len(listed)} card(s) of this machine\n"
                      "  unset CUDA_VISIBLE_DEVICES")
        else:
            remedy = ("  # it must list the card; if it does not, install or update the NVIDIA driver.  In a container\n"
                      "  # or a WSL system the card has to be passed through to it.  A machine meant to have no card\n"
                      "  # (it prepares or renders only): export WOOF_HEX_NO_LOCAL_GPU=1\n"
                      "  nvidia-smi")
        return [
            Finding(
                subject=_ARCHITECTURE_SUBJECT,
                status=MISSING,
                detail=f"no NVIDIA card this process can use, so no forecast runs here ({why})",
                remedy=remedy,
                required=True,
                evidence=dict(probe),
            )
        ]
    compute = (int(probe["compute"][0]), int(probe["compute"][1]))
    name = str(probe.get("name") or "unnamed device")
    status = architecture_status(compute)
    evidence: dict[str, object] = dict(status.as_dict())
    evidence["name"] = name
    card = (
        f"{name}, compute capability {compute[0]}.{compute[1]} ({status.sm})"
    )
    floor = cuda_runtime_floor()
    floor_major = None if floor is None else floor // 1000
    if "nvrtc_targets" not in probe:
        error = probe.get("nvrtc_error", "no answer")
        evidence["nvrtc_error"] = error
        extra = _GPU_EXTRA_BY_MAJOR.get(floor_major) if floor_major else None
        remedy = (
            f"  # NVRTC could not be asked which targets it compiles for, and\n"
            f"  # every kernel is compiled by NVRTC when the run starts; the\n"
            f"  # CUDA extra installs CuPy with the NVRTC it loads\n"
        )
        if extra:
            remedy += f'  pip install "{DISTRIBUTION_NAME}[{extra}]"'
        return [
            Finding(
                subject=_ARCHITECTURE_SUBJECT,
                status=MISSING,
                detail=(
                    f"{card}: NVRTC could not be asked which targets it "
                    f"compiles for ({error}), so no kernel could be built on "
                    f"this install"
                ),
                remedy=remedy.rstrip("\n"),
                required=True,
                evidence=evidence,
            )
        ]
    targets = tuple(int(value) for value in probe["nvrtc_targets"])
    evidence["nvrtc_targets"] = [f"compute_{value}" for value in targets]
    target = compute[0] * 10 + compute[1]
    if target not in targets:
        if targets and target > max(targets):
            newer = f"CUDA {floor_major} " if floor_major else ""
            remedy = (
                f"  # this NVRTC generates code up to compute_{max(targets)}, "
                f"older than the card;\n"
                f"  # a newer {newer}NVRTC lists compute_{target}\n"
                f"  pip install --upgrade nvidia-cuda-nvrtc"
            )
        else:
            remedy = (
                f"  # NOT a pip problem.  The CUDA toolkit this port requires "
                f"generates no\n"
                f"  # code for compute_{target}; run the CUDA lane on a card "
                f"it lists"
            )
        return [
            Finding(
                subject=_ARCHITECTURE_SUBJECT,
                status=MISSING,
                detail=f"{name}: {nvrtc_refusal(compute, targets)}",
                remedy=remedy,
                required=True,
                evidence=evidence,
            )
        ]
    detail = f"{card}: admitted, {status.describe()}"
    if not status.anchored:
        detail += (
            "; the forecast door measures the numeric route on this card "
            "before a run"
        )
    return [
        Finding(
            subject=_ARCHITECTURE_SUBJECT,
            status=VERIFIED,
            detail=detail,
            evidence=evidence,
        )
    ]


#: The globes of the README's first forecast, the one to prefer first, and the free memory each asks of a card.
FIRST_GLOBES = ((120, 13112), (240, 7623))


def first_globe(memory_bytes: int) -> tuple[int, int]:
    """The globe a card of this much memory starts with.

    THE BREAKAGE: READY on a 10 or 12 GB card named the 120 km globe, which that card is refused."""

    return next((row for row in FIRST_GLOBES if memory_bytes >= row[1] * 2**20), FIRST_GLOBES[-1])


def check_cards() -> list[Finding]:
    """One line for each card: its name, memory, family and driver, read without starting CUDA.

    THE BREAKAGE (0.7.13): the report judged the CUDA software and never said which card, how much of its memory is
    free, or which driver it found."""

    if _no_local_gpu() or _amd_backend():
        return []
    found = []
    driver = cards.driver_version() or "unknown"
    for index, card in enumerate(cards.installed_cards()):
        total, free = card.memory_bytes / 2**30, card.free_bytes / 2**30
        words = f"{card.name}, {total:.0f} GiB ({free:.1f} free), {card.architecture}, driver {driver}"
        km, need = first_globe(card.memory_bytes)
        if card.memory_bytes < need * 2**20:
            words += f"; the first example, the {km} km globe, needs {need / 1024:.1f} GiB"
        elif card.free_bytes < need * 2**20:
            words += (f"; other programs hold too much of it for the first example, the {km} km globe "
                      f"({need / 1024:.1f} GiB)")
        found.append(Finding(subject=f"card {index}", status=INFO if ";" in words else VERIFIED, detail=words,
                             brief=words, evidence=card._asdict()))
    return found


#: The engine range, DERIVED rather than restated.  ``engine_pin`` computes
#: it from a table of measured verdicts; the version numbers live there and
#: nowhere else, because this constant used to be a second copy of a number
#: the declaration also carried, and copies drift.

def _engine_folded_into() -> str | None:
    """The distribution that ships both this package and the engine (a folded build), or None when they are apart."""
    try:
        from importlib.metadata import packages_distributions
        from . import engine_pin

        provided = packages_distributions()
        # (Recast WOOF) the engine and this package share the top-level import name woof
        engine = set(provided.get("woof", ()))
        mine = set(provided.get((__package__ or "woof.hex").split(".")[0], ()))
    except Exception:  # metadata that cannot be read says nothing about folding
        return None
    shared = sorted(engine & mine)
    return shared[0] if shared else None


_FOLDED = "in the same distribution as this package"


def _range_words(installed: str | None) -> str:
    """Where an installed engine stands against the declared range, read from the version, not assumed.

    THE BREAKAGE THIS PREVENTS (the 0.7.0 candidate, 26 Nov 2026): a wheel installed with ``--no-deps`` beside
    gpuwm 3.0.7 printed "gpuwm 3.0.7 is installed, inside this release's range (gpuwm>=3.0.8,<3.1)".  pip keeps an
    engine out of range away from an ordinary install; a source checkout or ``--no-deps`` does not.

    An engine folded into the same distribution as this package carries that distribution's version, which the
    separate engine range does not order: a plain install of such a build printed "OUTSIDE this release's range,
    which pip would not have installed", which reads as a broken install.  It is named as folded instead.
    """
    folded = _engine_folded_into()
    if folded:
        return f"{_FOLDED} ({folded}), so the separate engine range does not apply to it"
    if not installed:
        return "against this release's range"
    try:
        from . import engine_pin
        key = engine_pin._key(str(installed).split("+")[0])
        if not key:
            return "against this release's range"
        floor = engine_pin._key(engine_pin.gpuwm_floor())
        ceiling = engine_pin._key(engine_pin.gpuwm_ceiling())
    except Exception:  # a version string this table cannot order is named, not judged
        return "against this release's range"
    if floor <= key < ceiling:
        return "inside this release's range"
    return "OUTSIDE this release's range, which pip would not have installed"


def _engine_where(installed: str | None) -> str:
    """The range words with the declared requirement, which a folded engine does not take."""
    where = _range_words(installed)
    return where if where.startswith(_FOLDED) else f"{where} ({_requirement()})"


def _requirement() -> str:
    from . import engine_pin

    return engine_pin.gpuwm_requirement()


_SEAM_SUBJECT = "woof seam bytes (the sixteen-file pin)"


def _check_seam_bytes(installed: str) -> Finding:
    """Do the installed engine's bytes match the ones the port pins?

    A VERSION comparison cannot answer this and a byte comparison can: the
    version is what the finding NAMES so a user can act, the bytes are what
    it knows.  The two are kept apart deliberately, because the walk's
    victim was a report that compared 2.5.7 against a floor of 2.5.5, found
    it higher, and called the estate healthy.
    """

    from . import engine_pin

    wanted = engine_pin.wanted_version()
    root = engine_pin.installed_root()
    if root is None:
        return Finding(
            subject=_SEAM_SUBJECT,
            status=INFO,
            detail=(
                "woof is installed but its files could not be located on "
                "disk, so the seam bytes were not compared.  The forecast "
                "hashes them at launch and records the result in its receipt."
            ),
        )
    try:
        inspection = engine_pin.inspect_seam(root)
    except Exception as error:  # pragma: no cover - a broken manifest module
        return Finding(
            subject=_SEAM_SUBJECT,
            status=INFO,
            detail=(
                f"the seam manifest could not be read ({error}), so the "
                "installed engine's bytes were not compared here"
            ),
        )

    total = len(engine_pin.seam_manifest())
    if inspection.misdeclared:
        # INFO, not a blocking gap, since 2026-10-10: the byte match is
        # evidence a receipt records (engine_pin.identity_of) and the
        # forecast runs on this install.
        return Finding(
            subject=_SEAM_SUBJECT,
            status=INFO,
            detail=(
                f"woof {installed} is installed and its {inspection.checked} "
                f"seam files are, byte for byte, the measured row of the "
                f"admitted engine woof {inspection.engine}.  An admitted "
                "engine is keyed by its version string and its bytes "
                "together, so a forecast on this install runs and its "
                f"receipt names it as woof {installed} with no measured "
                f"row, not as that engine and not as the pin ({wanted})."
            ),
            evidence={
                "installed": installed,
                "bytes_of": inspection.engine,
                "wanted": wanted,
                "root": str(root),
            },
        )
    if not inspection.drifted:
        row = (
            f" -- the measured row of the admitted engine woof "
            f"{inspection.engine}, not the public pin ({wanted})"
            if inspection.admitted
            else ""
        )
        return Finding(
            subject=_SEAM_SUBJECT,
            status=VERIFIED,
            detail=(
                f"woof {installed}: {inspection.checked} of {total} pinned "
                f"files are in this install and all {inspection.checked} match"
                f"{row}"
            ),
            evidence={
                "root": str(root),
                "matched": inspection.checked,
                "not_in_site_packages": list(inspection.absent),
                "wanted": wanted,
                "engine": inspection.engine,
                "admitted": inspection.admitted,
            },
        )

    named = installed or engine_pin.version_from_moved(inspection.moved) or "this"
    where = _engine_where(installed)
    base, row, ran = _engine_measurement(installed)
    moved = tuple(sorted(inspection.moved))
    if row is not None and tuple(sorted(row.moved)) == moved:
        known = f"the same {len(moved)} this release measured file by file on the published woof {base}"
    elif row is not None:
        known = (f"which is not the set of {len(row.moved)} this release measured file by file on the published "
                 f"woof {base}, so these are not that release's bytes")
    else:
        known = f"and this release has no file-by-file measurement of woof {base or named}"
    ran_words = (f"  woof {base} is one of the engines this release's tests and a forecast ran on."
                 if ran else "")
    # INFO, not a blocking gap, since 2026-10-10: this finding used to say "the forecast lane
    # refuses at launch", and it did.  A byte difference from the measured
    # engine names no breakage, so the forecast runs and its receipt records
    # the moved files (engine_pin.identity_of).
    return Finding(
        subject=_SEAM_SUBJECT,
        status=INFO,
        detail=(
            # 0.6.0 said "the engine this port was measured against is 2.9.7" on an install whose range is
            # 3.0 only, beside a README naming two more engine versions.  The 2.9.7 is the seam manifest's own
            # measurement, and the line now says that and names the range.
            # 0.7.8 on gpuwm 3.0.16 said "The seam manifest was last measured on gpuwm 3.0.14" one line above
            # "gpuwm 3.0.16: tested with this release", which read as 3.0.16 being untested.  The manifest holds
            # 3.0.14's bytes; 3.0.16 was run, tested and measured file by file.  The line now says each of those.
            f"woof {named} is installed, {where}.  "
            f"The seam manifest holds the bytes of woof {wanted}; compared one by one, "
            f"{len(moved)} of {inspection.checked} of its checkable files differ on this engine, "
            f"{known}.{ran_words}  "
            "Information, not a gate: the forecast runs on this install and its receipt records the difference "
            "(arwen_engine_pin).  Moved: "
            + ", ".join(moved)
        ),
        evidence={
            "installed": installed,
            "wanted": wanted,
            "declared": _requirement(),
            "moved": list(moved),
            "measured_row": None if row is None else list(row.moved),
            "ran_on": ran,
            "root": str(root),
        },
    )


def _engine_measurement(installed: str | None) -> tuple[str, object, bool]:
    """The installed engine's version without a local label, this release's file-by-file seam row for it (or None),
    and whether this release's tests and a forecast ran on it.

    THE BREAKAGE THIS PREVENTS (0.7.8 final pass, 16 Dec 2026): on gpuwm 3.0.16 doctor printed "The seam manifest
    was last measured on gpuwm 3.0.14" and, below it, "gpuwm 3.0.16: tested with this release"; a reader took the
    first for 3.0.16 being untested.  Both woof lines read this one answer, so they cannot disagree.
    """

    from . import engine_pin

    base = str(installed or "").split("+")[0]
    try:
        row = engine_pin.engine(base) if base else None
    except Exception:  # a table that cannot be read measures nothing
        row = None
    return base, row, base in engine_pin.supported_versions()


def _measured_words(row: object) -> str:
    """What the support line says about the seam row of an engine this release ran on."""

    from . import engine_pin

    if row is None:
        return "; this release has no file-by-file measurement of its seam files"
    try:
        wanted = engine_pin.wanted_version()
    except Exception:  # no usable row: the seam line says so on its own
        return ", and measured its seam files file by file"
    if not row.moved:
        return f", and measured its seam files file by file: they are the seam manifest's bytes (woof {wanted})"
    return (f", and measured its seam files file by file: {len(row.moved)} differ from the bytes of woof {wanted} "
            "that the seam manifest holds")


def _check_engine_support(installed: str) -> Finding:
    """The installed woof against this release's supported list, and the features it is too old for."""

    from . import engine_pin

    tested = engine_pin.supported_versions()
    missing = engine_pin.features_missing_on(installed)
    if installed == engine_pin.installed_version():
        # (WOOF) one package carries both engines, so there is no second version to match
        return Finding(
            subject="engine versions this release carries",
            status=INFO,
            detail=f"WOOF {installed} carries the engine of gpuwm {engine_pin.CARRIED_GPUWM}; no feature needs a newer one",
            remedy="",
            evidence={"installed": installed, "carried_gpuwm": engine_pin.CARRIED_GPUWM, "tested": list(tested),
                      "too_old_for": [row["id"] for row in missing]},
        )
    base, row, ran = _engine_measurement(installed)
    if ran:
        detail = (f"woof {installed}: tested with this release, which ran its tests and a forecast on woof {base}"
                  + _measured_words(row))
    elif engine_pin._key(base) < engine_pin._key(engine_pin.gpuwm_floor()):
        # A gap, not a note: every command that needs the engine stops on it (woof.hex.cli).
        return Finding(
            subject="woof versions this release supports",
            status=MISSING,
            detail=(f"woof {installed}: older than this release's minimum, {engine_pin.gpuwm_floor()}, so no forecast starts. "
                    f"Tested: {', '.join(tested)}"),
            remedy=engine_pin.update_command(),
            required=True,
            evidence={"installed": installed, "tested": list(tested), "too_old_for": [row["id"] for row in missing]},
        )
    else:
        detail = f"woof {installed}: not one this release was tested with; it runs, and nothing is refused for that"
    if missing:
        detail += (f"; {len(missing)} feature{'s need' if len(missing) > 1 else ' needs'} a newer woof: "
                   + "; ".join(f"{row['feature'].replace('`', '')} (woof {row['needs']})" for row in missing))
    detail += f".  Tested: {', '.join(tested)}"
    return Finding(
        subject="woof versions this release supports",
        status=INFO,
        detail=detail,
        remedy="pip install -U recast-woof" if missing else "",
        brief=(f"{len(missing)} feature{'s need' if len(missing) > 1 else ' needs'} one newer than woof "
               f"{installed}: pip install -U recast-woof" if missing else "" if ran else f"woof {installed} is not one this release was tested with; "
               "it runs"),
        evidence={"installed": installed, "tested": list(tested), "too_old_for": [row["id"] for row in missing]},
    )


def check_physics_seam() -> list[Finding]:
    """woof: the installed distribution, its BYTES, the versions supported, and the checkout the pin needs.

    Separate findings, because they are different facts with
    different remedies, and folding them into one is how "woof is
    installed" got read as "the forecast lane will run".

    The second one is the check the 2026-08-27 walk found missing.  It is a
    byte comparison, not a version comparison: the version is what the
    report NAMES, and the bytes are what it knows.  Every pinned path the
    installed engine carries is hashed here -- at 2.5.8 that is all sixteen,
    at 2.5.7 and below fifteen -- so this costs one hash of small files and
    needs no card, no network and no checkout.
    """

    from . import engine_pin

    findings: list[Finding] = []
    installed = _distribution_version("recast-woof")
    if installed is None:
        findings.append(
            Finding(
                subject="woof (the physics seam)",
                status=MISSING,
                detail="no woof distribution is installed in this interpreter",
                remedy=engine_pin.remedy(),
                required=True,
            )
        )
    else:
        findings.append(
            Finding(
                subject="woof (the physics seam)",
                status=PRESENT,
                detail=f"woof {installed} is installed",
                evidence={"version": installed, "declared": _requirement()},
            )
        )
        findings.append(_check_seam_bytes(installed))
        if not _engine_folded_into():
            findings.append(_check_engine_support(installed))
    findings.append(_check_checkout_reach())
    return findings


def _check_checkout_reach() -> Finding:
    """Whether the installed woof can serve as the forecast's seam source.

    THE BREAKAGE THIS SHAPE PREVENTS, measured 2026-08-28 on a virtualenv
    holding only the published 2.5.8 wheels: this finding was a CONSTANT
    string saying "an installed woof satisfies pip and does not satisfy the
    pin", and it printed one line under an OK line reading "16 of 16 pinned
    files are in this install and all 16 match".  Two adjacent lines, one of
    them false, and the false one is the one that tells a user to go and
    clone something.  A reason that is typed once and never re-measured
    outlives the defect it was written for, so this one is DERIVED from the
    same inspection the line above it prints.

    Since 0.3.2 the driver's ``verify_arwen_checkout_git`` names an
    install by its version and pip's RECORD digest where it names a clone by
    its commit, so an install that carries all sixteen paths IS the seam
    source and no clone is asked for.
    """

    from . import engine_pin

    subject = "woof seam source (the forecast only)"
    tail = (
        "  The init and render doors need neither: they import no woof and "
        "drive Rust binaries instead."
    )
    wanted = engine_pin.wanted_version()
    root = engine_pin.installed_root()
    absent: tuple[str, ...] = ()
    total = len(engine_pin.seam_manifest())
    if root is not None:
        try:
            absent = engine_pin.inspect_seam(root).absent
        except Exception:  # pragma: no cover - a broken manifest module
            absent = ()
    if root is None or absent:
        missing = ", ".join(absent) if absent else "the pinned paths"
        count = len(absent) or total
        return Finding(
            subject=subject,
            status=INFO,
            detail=(
                f"{count} of the {total} pinned paths "
                f"{'is' if count == 1 else 'are'} not in this install "
                f"({missing}), so the installed distribution "
                "cannot satisfy the seam pin on its own.  Install woof "
                f"{wanted}, or pass a git clone of woof at v{wanted} as "
                "--gpuwm-checkout." + tail
            ),
            evidence={"absent": list(absent), "wanted": wanted},
        )
    return Finding(
        subject=subject,
        status=INFO,
        detail=(
            f"all {total} pinned paths resolve from this install, so the "
            "forecast runs on it with no --gpuwm-checkout and its receipts "
            "name the install by version and pip's RECORD digest.  A git "
            "clone of woof passed as --gpuwm-checkout is named by commit "
            "instead." + tail
        ),
        evidence={"absent": [], "wanted": wanted},
    )


def check_engines() -> list[Finding]:
    """Required Rust binaries and the command that stages them."""

    findings: list[Finding] = []
    # Asked once, of the INSTALLED woof, and reported plainly: whether the
    # one-command staging route can supply these engines at all on this box.
    # woof's published 2.5.2 bundles rw_wrfbatch and none of the MPAS
    # binaries, so "run woof fetch-bridges" is a complete answer for one of
    # the three engines here and no answer at all for the other two.  A
    # report that does not distinguish those sends a user round a loop.
    supplied = {spec.name: engines.gpuwm_bundles(spec) for spec in engines.ENGINES}
    unsupplied = sorted(name for name, ok in supplied.items() if ok is False)
    if unsupplied:
        findings.append(
            Finding(
                subject="woof fetch-bridges coverage",
                status=INFO,
                detail=(
                    "the woof installed here bundles no "
                    f"{', '.join(unsupplied)}, so `{engines.FETCH_COMMAND}` "
                    "cannot supply "
                    f"{'them' if len(unsupplied) > 1 else 'it'}.  A later "
                    "woof release adds these artifacts; until then they come "
                    "from a source build."
                ),
                evidence={"not_bundled": unsupplied},
            )
        )
    for spec in engines.ENGINES:
        path, source = engines.locate(spec)
        if path is not None:
            findings.append(
                Finding(
                    subject=f"{spec.name} ({spec.subject})",
                    status=VERIFIED,
                    detail=f"found via {source}: {path}",
                    required=True,
                    evidence={"path": str(path), "resolved_from": source},
                )
            )
            continue
        if (engines.chmod_remedy(source) is None and not any(os.environ.get(name) for name in (*spec.env_names, spec.gpuwm_env))
                and engines.fetched_on_first_use(spec)):
            # THE BREAKAGE THIS ENDS (woof hex 0.7.13): an install from source was told that six required programs were
            # missing and doctor exited 1, though the first run that needs one downloads it.
            findings.append(
                Finding(
                    subject=f"{spec.name} ({spec.subject})",
                    status=INFO,
                    detail="not here yet; the first run that needs it downloads it by itself (a few MB, checked by "
                           "SHA-256)",
                    remedy=f"{engines.FETCH_COMMAND}   # fetches it now",
                    evidence={"resolution_order": engines.resolution_order(spec)},
                )
            )
            continue
        findings.append(
            Finding(
                subject=f"{spec.name} ({spec.subject})",
                status=MISSING,
                detail=(
                    f"{source}.  Without it {spec.what_breaks}.  "
                    f"Looked at: {engines.resolution_order(spec)}"
                ),
                remedy=engines.chmod_remedy(source) or engines.remedy(spec),
                required=True,
                brief="there, but not executable" if engines.chmod_remedy(source) else "not in this install",
                evidence={"resolution_order": engines.resolution_order(spec)},
            )
        )
    findings.append(_check_observation_scorer())
    return findings


def _check_observation_scorer() -> Finding:
    """The observation scorer: absent only from a build of the sdist without a woof checkout."""

    from . import observation_scorecard

    subject = "hex_obs_scorecard (the observation scorer)"
    try:
        path = observation_scorecard.binary("hex_obs_scorecard")
    except FileNotFoundError as error:
        return Finding(subject=subject, status=MISSING, required=False,
                       brief="not in this install; forecasts run without it",
                       detail=f"{error}.  Forecasts still run; `woof hex score` records NOT_MEASURED.")
    return Finding(subject=subject, status=VERIFIED, detail=f"found: {path}", evidence={"path": path})


def check_assets() -> list[Finding]:
    """The mesh pair: this distribution carries none; `woof hex global` fetches its row's published mesh."""

    return [
        Finding(
            subject="mesh grid + static pair",
            status=INFO,
            detail=(
                "external assets.  This distribution carries no mesh.  "
                "`woof hex global` fetches its row's published NCAR mesh "
                "itself and builds the static from the geography; every other "
                "door that needs a mesh takes --grid and --static explicitly "
                "and refuses rather than guess a default.  Two routes exist "
                "there: generate a mesh of any resolution with the staged "
                "rw_mpas_mesh and rw_mpas_static binaries, or supply an "
                "existing grid/static pair."
            ),
            evidence={"bridge_directory": str(engines.USER_BRIDGE_DIR)},
        )
    ]


def check_on_demand_assets() -> list[Finding]:
    """The pinned files already in the cache, each checked against its pin; the rest are one line.

    Nothing is fetched and the cache is not changed.  THE BREAKAGE (0.7.13): the report offered the kernel files of
    several compilers, of which a machine uses one; :func:`check_kernel_pack` names that one."""
    from . import assets
    try:
        rows = assets.staged_rows()
    except (OSError, ValueError, KeyError) as error:
        return [Finding(subject='on-demand assets', status=MISSING, required=True,
                        detail=str(error), remedy=_REINSTALL)]
    loaded = _packs_this_install_loads()
    findings = []
    for row in rows:
        if row['status'] not in ('invalid', 'staged'):
            continue
        bad = row['status'] == 'invalid'
        # THE BREAKAGE (0.7.15 before its release): an offline folder held a broken CUDA 13 pack, and a CUDA 12 install,
        # which never loads it, was told NOT READY and that the fix was to fetch it.
        unused = bad and row.get('kind') == 'kernel-pack' and loaded is not None and row['name'] not in loaded
        findings.append(Finding(
            subject=row['name'], status=(WARN if unused else MISSING) if bad else VERIFIED,
            detail=row['detail'] + ("; this install does not load it, so no forecast needs it" if unused else ""),
            required=bad and not unused,
            remedy=f"woof hex fetch-assets --only {row['name']}" if bad and not unused else '',
            evidence={'path': row['path'], 'sha256': row['sha256']}))
    absent = [row['name'] for row in rows if row['status'] not in ('invalid', 'staged')]
    if absent:
        findings.append(Finding(subject='kernel files not on this machine', status=INFO,
                                detail=f"{', '.join(absent)}; on demand: fetched on first use, the one its compiler and card use"))
    return findings


def _packs_this_install_loads() -> set[str] | None:
    """The kernel files this install's compiler and cards load (:func:`woof.hex.assets.compatible_pack`); None where
    the compiler cannot be read."""

    identity = (_compiler_identity_probe() or {}).get("identity")
    if not isinstance(identity, dict) or not identity.get("nvrtc"):
        return None
    from . import assets
    from .cuda_backend.aot import OLDER_ARCHITECTURES
    try:
        pins = assets.load_pins()
        families = {None, *(sm for sm in cards.installed_architectures() if sm in OLDER_ARCHITECTURES)}
        return {name for name in (assets.compatible_pack(identity, pins, card)[0] for card in families) if name}
    except (OSError, ValueError, KeyError):
        return None


def _compiler_identity_probe() -> dict[str, object] | None:
    """The loaded NVRTC's identity (``woof.hex.cuda_backend.aot.compiler_identity``), in a short-lived process.

    It loads NVRTC and reads its version and library digest; it compiles nothing and touches no device.  When CuPy
    imports, ``cupy`` carries its version, so a failure past that point is told apart from an install with no CUDA
    extra (:func:`check_kernel_pack`), and ``cupy_missing`` names the private compiler names this CuPy lacks.
    """

    code = (
        "import json, sys\n"
        "out = {}\n"
        "try:\n"
        "    import cupy\n"
        "    out['cupy'] = str(cupy.__version__)\n"
        "    from woof.hex.cuda_backend.aot import compiler_identity\n"
        "    out['identity'] = compiler_identity()\n"
        "except Exception as error:\n"
        "    out['error'] = f'{type(error).__name__}: {error}'\n"
        "    if 'cupy' in out:\n"
        "        try:\n"
        "            from woof.hex.cuda_backend.cupy_compat import census\n"
        "            out['cupy_missing'] = census()['missing']\n"
        "        except Exception:\n"
        "            pass\n"
        "sys.stdout.write(json.dumps(out))\n"
    )
    try:
        probe = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               errors="replace", timeout=_PROBE_TIMEOUT_S)
        document = json.loads((probe.stdout or "").strip() or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    return document if isinstance(document, dict) else None


def check_host_memory() -> list[Finding]:
    """This computer's own memory, and the largest globe its free part holds (:mod:`woof.hex.host_need`)."""

    from . import host_need

    subject = "this computer's memory"
    free = host_need.available_mib()
    if free is None:
        return [Finding(subject=subject, status=INFO, detail="the free memory cannot be read here")]
    need = {name: host_need.forecast_mib(cells, route="arwen") for name, cells in
            (("240 km", 10_242), ("120 km", 40_962), ("60 km", 163_842), ("30 km", 655_362))}
    evidence = {"available_mib": free, "forecast_mib": need}
    words = ", ".join(f"{name} {mib / 1024:,.0f} GB" for name, mib in need.items())
    cells = host_need.largest_cells(free)
    detail = (f"{free / 1024:,.0f} GB is free: it holds a forecast of up to about {cells:,} cells "
              f"(a globe's forecast with the default physics holds about: {words}; compiles, maps and products use what "
              "is left)")
    if free < need["240 km"]:
        return [Finding(subject=subject, status=WARN, evidence=evidence,
                        detail=f"{free / 1024:,.1f} GB is free, less than the smallest forecast globe holds ({words})",
                        remedy="# close other programs, or run hex on a computer with 16 GB of memory or more")]
    return [Finding(subject=subject, status=INFO, detail=detail, evidence=evidence)]


def check_kernel_pack() -> list[Finding]:
    """Whether the loaded NVRTC has a pinned prebuilt kernel pack.

    THE BREAKAGE (woof hex 0.4.12 post-publish check, 2026-11-05): a fresh ``[gpu-cu13]`` install pulled NVRTC
    13.5.37, published after the gate; no pack was pinned for it, so the first forecast compiled every kernel
    through NVRTC for about 100 s before its first step, and doctor printed "Every check passed".  A mismatch is
    a WARN: forecasts still run, only the first start of each kernel is slow.

    The packs are CUDA's: with the AMD backend selected nothing here applies, and the HIP runtime finding names the
    compiler. THE BREAKAGE (0.7.13): on an AMD machine this check told the user to upgrade woof hex because the CUDA
    kernel compiler identity could not be read, when ROCm's hipcc was not on PATH.
    """

    if _amd_backend():
        return []
    subject = "prebuilt kernel pack"
    probe = _compiler_identity_probe()
    identity = (probe or {}).get("identity")
    if not isinstance(identity, dict) or not identity.get("nvrtc"):
        reason = (probe or {}).get("error") or "the compiler probe did not answer"
        if (probe or {}).get("cupy") and (probe or {}).get("error"):
            # THE BREAKAGE (woof hex 0.7.10 on CuPy 14.3.0, 17 Dec 2026): CuPy imported, the identity raised
            # AttributeError (CuPy had removed _get_cupy_cache_key), and this check printed it as INFO beside "Every
            # check passed".  Without an identity the prebuilt pack, the kernel plan and the warm kernel store are
            # all refused.  A CuPy that imports and an identity that cannot be read is a failure.
            missing = (probe or {}).get("cupy_missing") or []
            return [Finding(subject="CUDA kernel compiler identity", status=MISSING, required=True,
                            detail=(f"CuPy {probe['cupy']} is installed but its kernel compiler identity cannot be "
                                    f"read ({reason}); the prebuilt kernel pack, the kernel plan and the warm kernel "
                                    "store are refused, so every CUDA module compiles through NVRTC on first use"),
                            remedy=("# a woof hex that reads this CuPy's compiler identity\n"
                                    "pip install --upgrade recast-woof"),
                            evidence={"cupy": probe["cupy"], "error": reason,
                                      **({"cupy_private_names_missing": missing} if missing else {})})]
        return [Finding(subject=subject, status=INFO,
                        detail=f"no CUDA compiler loaded here ({reason}); packs apply once a CUDA extra is installed")]
    from . import assets
    try:
        pins = assets.load_pins()
        name, row, reason = assets.compatible_pack(identity, pins)
    except (OSError, ValueError, KeyError) as error:
        return [Finding(subject=subject, status=MISSING, required=False, detail=f"asset pins unavailable: {error}",
                        remedy=_REINSTALL)]
    from .cuda_backend.aot import OLDER_ARCHITECTURES
    loaded = ".".join(str(part) for part in identity.get("nvrtc", ()))
    evidence = {"loaded_nvrtc": loaded, "nvrtc_package": identity.get("nvrtc_package"),
                "nvrtc_library_sha256": identity.get("nvrtc_library_sha256")}
    families = cards.installed_architectures()
    # None is the file of the cards every pack holds; an older card family has a file of its own.
    wanted = sorted({sm if sm in OLDER_ARCHITECTURES else None for sm in families} or {None}, key=str)
    findings = []
    for card in wanted:
        named = f"{subject} ({card})" if card else subject
        if card:
            name, row, reason = assets.compatible_pack(identity, pins, card)
        if name is None:
            findings.append(_no_pack(named, card, identity, pins, reason, evidence))
            continue
        # A pack of the current cards is fetched as this card's own file, where it is pinned that way.
        mine = card or next((sm for sm in families if sm not in OLDER_ARCHITECTURES), None)
        with assets.inspection_only():
            path, _ = assets.resolve_pack(identity, card=mine)
        parts = row.get("parts") or {}
        if parts and mine and path is None and mine not in parts:
            findings.append(_no_pack(named, card, identity, pins, assets.no_images_line(mine, row), evidence))
            continue
        fetched = parts.get(mine) or {"name": name, "bytes": row["bytes"], "sha256": row["sha256"]}
        megabytes = f"{fetched['bytes'] / 1e6:.0f} MB"
        findings.append(Finding(
            subject=named, status=VERIFIED if path else INFO,
            detail=(f"{name} serves this install (NVRTC {loaded}, {identity.get('nvrtc_package')}); its kernels were "
                    f"built with {row.get('compiler', {}).get('nvrtc_package') or 'NVRTC ' + str(row.get('compiler', {}).get('nvrtc'))}"
                    + ("" if path else f"; {megabytes}, fetched by the first run")),
            remedy="" if path else f"woof hex fetch-assets --only {fetched['name']}",
            brief="on this machine" if path else f"{megabytes}, fetched once by the first run",
            evidence={**evidence, "pack": name, "sha256": fetched["sha256"],
                      **({} if path else {"to_download": fetched["bytes"], "what": "GPU kernels"})}))
    return findings


def _no_pack(subject, card, identity, pins, reason, evidence) -> Finding:
    """No pinned kernels for this compiler, or for this older card: forecasts run, the first one compiles."""

    from . import assets
    candidates = assets._packs(pins, identity["nvrtc"][0], card)
    pinned = assets.pinned_compilers(candidates)
    wait = "about 2 minutes, once; later runs keep them"
    return Finding(subject=subject, status=WARN,
                   detail=(f"{reason}.  Pinned: {', '.join(pinned) or 'none'}.  Forecasts still run; the first "
                           f"start of each kernel compiles through NVRTC ({wait})."),
                   remedy="",
                   brief=f"none for this compiler; the first run compiles its kernels ({wait})",
                   evidence={**evidence, "pinned": pinned})


def _physics_download() -> dict[str, object]:
    from .mpasphys import resources_fetch
    try:
        pins, _ = resources_fetch.load_manifest()
    except Exception:  # noqa: BLE001 - a source checkout has no sealed manifest
        return {}
    size = sum(row["bytes"] for row in [*pins["assets"], *pins.get("upstream_files", [])])
    return {"to_download": size, "what": "physics tables"}


def check_physics_resources() -> list[Finding]:
    """Report MPAS cache readiness without fetching, compiling or opening a GPU."""
    from .mpasphys import resources_build as resources
    from .mpasphys import resources_fetch

    remedy = 'woof hex physics-resources fetch'
    subjects = {'thompson-tables': 'MPAS physics DATA (Thompson + upstream tables)',
                'physics-resources': 'MPAS physics packet',
                'pool-reader': 'MPAS physics pool reader'}
    try:
        installed = resources.read_installed()['resources']
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [Finding(subject=subject, status=MISSING, required=True,
                        detail=f'invalid physics resource record: {error}', remedy=remedy)
                for subject in subjects.values()]
    findings = []
    for key, subject in subjects.items():
        if key not in installed:
            findings.append(Finding(subject=subject, status=INFO,
                                    detail=('not staged; the MPAS-physics route (the regional default, and the global default from a source without '
                                            'a gfs_v17 start) fetches it on first use'),
                                    remedy=remedy,
                                    evidence={'installed_record': str(resources.installed_record_path()),
                                              **(_physics_download() if key == 'thompson-tables' else {})}))
            continue
        try:
            path = resources.resolve_resource(key)
            evidence = resources_fetch.verify_installed_data() if key == 'thompson-tables' else {
                'path': str(path), 'sha256': installed[key]['sha256']}
        except (OSError, ValueError, KeyError, TypeError) as error:
            findings.append(Finding(subject=subject, status=MISSING, required=True,
                                    detail=str(error), remedy=remedy))
        else:
            findings.append(Finding(subject=subject, status=VERIFIED,
                                    detail='installed bytes match their recorded SHA-256 pins',
                                    evidence=evidence))
    return findings


def _geography_bytes(consumer: str) -> dict[str, object]:
    from woof.geog_assets import archive_for, datasets_staged_for

    pins = [archive_for(name) for name in datasets_staged_for(consumer)]
    return {"to_download": sum(pin.archive_bytes for pin in pins), "what": "land and terrain data",
            "unpacked_bytes": sum(pin.extracted_bytes for pin in pins)}


def _geography_size(consumer: str) -> str:
    """'2.9 GB to download, 30 GB unpacked' for what one door reads."""

    size = _geography_bytes(consumer)
    return f"{size['to_download'] / 1e9:.1f} GB to download, {size['unpacked_bytes'] / 1e9:.0f} GB unpacked"


def check_geography() -> list[Finding]:
    """Check the same default archive and datasets used by the static door."""
    def _mesh_geog_size() -> str:
        from woof.geog_assets import datasets_staged_for, size_phrase
        return size_phrase(datasets_staged_for("mesh"))
    try:
        from woof import rustwx_static
    except ImportError:
        return []  # The dependency check already reports the missing engine.
    root = rustwx_static.default_geog_root()
    refusal = rustwx_static.geog_refusal(root)
    if refusal is None:
        return [Finding("WPS_GEOG (mesh static)", VERIFIED,
                        f"{root} has the datasets required by the static builder", brief=str(root))]
    # A fresh install has fetched no geography yet: that is the documented first-run state, not a fault, and the
    # one command below stages it.  THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 installed from PyPI into an empty
    # home): `woof hex doctor` exited 1 on every fresh install until `woof fetch-geog` had run.  A dataset
    # directory that is there but unreadable (an interrupted extraction: no WPS index) is still a required gap.
    if root is None or not any(
            candidate.exists()
            for name in rustwx_static.missing_geog_datasets(root)
            for candidate in rustwx_static.geog_dataset_candidates(root, name)):
        return [Finding("WPS_GEOG (mesh static)", INFO,
                        "not fetched yet (the first-run state of a fresh install): fetch it once before the first "
                        "regional or global forecast; until then a run that builds a mesh static refuses before any "
                        "card",
                        remedy="woof fetch-geog --datasets mesh", next_step=True, evidence=_geography_bytes('mesh'),
                        brief=f"not fetched yet ({_geography_size('mesh')})")]
    return [Finding("WPS_GEOG (mesh static)", MISSING,
                    refusal.splitlines()[0],
                    remedy="woof fetch-geog --datasets mesh", required=True)]


def check_suite_geography() -> list[Finding]:
    """The geography the hrrrv5 / RRFS fork static reads, beside the mesh static's.

    THE BREAKAGE THIS PREVENTS (render-anywhere item 2, hex 0.6.2): doctor said "OK WPS_GEOG (mesh static) ... has the
    datasets required by the static builder", and every hrrrv5 init on that root then stopped for want of
    modis_landuse_20class_15s, which only the fork static reads. Each dataset is checked as fetch-geog checks it; one
    the init fetches by itself is reported with its size and source, not as a gap that blocks."""
    try:
        from woof import geog_assets, rustwx_static
        from .mpasphys.rrfs.cold_start_rrfs import load_producers, static_geog_datasets
    except ImportError:
        return []
    root = rustwx_static.default_geog_root()
    if root is None:
        return []   # check_geography already reports a machine with no geography
    root = Path(root)
    names: list[str] = []
    for row in load_producers()["producers"].values():
        if "static" in row:
            for name in static_geog_datasets(row).values():
                top = name.split("/")[0]
                if top not in names:
                    names.append(top)
    absent, fetchable = [], []
    for name in names:
        try:
            ok, _ = geog_assets.validate_dataset_dir(root, name)
        except (OSError, ValueError):
            ok = False
        if ok:
            continue
        absent.append(name)
        try:
            pin = geog_assets.archive_for(name)
        except ValueError:
            continue
        fetchable.append((name, pin))
    subject = "WPS_GEOG (hrrrv5 / RRFS fork static)"
    if not absent:
        return [Finding(subject, VERIFIED, f"{root} has the {len(names)} datasets the fork static reads")]
    unfetchable = [name for name in absent if name not in {n for n, _ in fetchable}]
    first = "hf"   # the host the init asks first (cold_start_rrfs.stage_missing_static_geog)
    sources = sorted({pin.download_source or (first if first in pin.available_sources else pin.available_sources[0])
                      for _, pin in fetchable})
    size = sum(pin.archive_bytes for _, pin in fetchable)
    detail = (f"{root} lacks {', '.join(absent)}, which the fork static reads (the mesh static does not)"
              + (f"; the first hrrrv5 / RRFS init fetches {', '.join(n for n, _ in fetchable)} by itself "
                 f"({size / 1e6:,.0f} MB from {', '.join(sources)}, size and sha256 pinned)" if fetchable else ""))
    return [Finding(subject, MISSING if unfetchable else INFO, detail, required=False,
                    remedy=f"woof fetch-geog --root {root} --datasets {','.join(absent)}")]


def check_hrrrv5_downloads() -> list[Finding]:
    """What the first hrrrv5 forecast downloads by itself, and whether it is staged: the RRFS physics tables and the
    TEMPO aerosol climatology. Never fetches; INFO when absent (a first-run state), with the command that stages it.

    THE BREAKAGE THIS PREVENTS (a runner on the published woof hex 0.7.6, 9 Dec 2026): doctor said "Every check
    passed" on a machine whose first hrrrv5 forecast then downloaded about 1 GB of RRFS tables (and the 148 MB aerosol
    table at the start) while holding the card, and named neither."""
    findings: list[Finding] = []
    try:
        from .mpasphys import resources_build as resources
        from .mpasphys.native_library_build import source_manifest
        from .mpasphys.resources_fetch import HRRRV5_PIN_SET
        tables = source_manifest(HRRRV5_PIN_SET)["tables"]
        root = Path(resources.default_cache()) / "rrfs-tables"
        absent = {name: row for name, row in tables.items() if not (root / row["sha256"] / name).is_file()}
        subject = "RRFS physics tables (hrrrv5)"
        if absent:
            size = sum(int(row.get("bytes") or 0) for row in absent.values())
            findings.append(Finding(subject, INFO,
                                    f"{len(absent)} of {len(tables)} not staged in {root} ({size / 1e6:,.0f} MB); the "
                                    "first hrrrv5 forecast downloads them, before it takes the card",
                                    remedy="woof hex physics-resources fetch",
                                    evidence={"to_download": size, "what": "hrrrv5 tables"}))
        else:
            findings.append(Finding(subject, VERIFIED, f"all {len(tables)} staged in {root}"))
    except Exception as error:  # noqa: BLE001 - a report line, never a crash of doctor
        findings.append(Finding("RRFS physics tables (hrrrv5)", INFO, f"could not be checked: {error}"))
    try:
        from woof.ingest.wif_climatology import resolve_wif_climatology
        resolution = resolve_wif_climatology(None)
        subject = "TEMPO aerosol climatology (hrrrv5)"
        if getattr(resolution, "resolved", None):
            where = getattr(resolution, "path", None) or "resolved"
            origin = getattr(resolution, "origin", "") or ""
            findings.append(Finding(subject, VERIFIED, f"{where} ({origin})" if origin else f"{where}"))
        else:
            findings.append(Finding(subject, INFO,
                                    "QNWFA_QNIFA_SIGMA_MONTHLY.dat not staged (148 MB download); the first hrrrv5 "
                                    "start downloads it",
                                    remedy="woof fetch-tables --wif --wif-only",
                                    evidence={"to_download": 148_000_000, "what": "hrrrv5 aerosol"}))
    except Exception as error:  # noqa: BLE001
        findings.append(Finding("TEMPO aerosol climatology (hrrrv5)", INFO, f"could not be checked: {error}"))
    return findings


def check_gfs_v17_downloads() -> list[Finding]:
    """What the first ``gfs_v17`` forecast (the default globe) downloads by itself, and what of it is here. Never fetches.

    THE BREAKAGE THIS ENDS (woof hex 0.7.13): doctor named none of the 3 GB of tables the plain ``woof hex global``
    of a new install downloads, 2 GB of it aerosol climatology for the start's two months."""
    subject = "gfs_v17 tables (the default globe)"
    try:
        from . import table_store
        from .assets import fetch_size
        state = table_store.gfs_v17_state()
    except Exception as error:  # noqa: BLE001 - a report line, never a crash of doctor
        return [Finding(subject, INFO, f"could not be checked: {error}")]
    missing = []
    for key, words in (("small", "radiation and photochemistry"), ("tempo", "TEMPO cloud")):
        gone, whole, size = state[key]
        if gone:
            missing.append(f"{gone} of {whole} {words} tables ({fetch_size(size)})")
    months = state["months"]
    if len(months) < 12:
        missing.append(f"aerosol files for {'every month' if not months else 'the months other than ' + ', '.join(map(str, months))}"
                       f" ({fetch_size(state['month_bytes'])} each; a start reads two)")
    if not missing:
        return [Finding(subject, VERIFIED, f"all in {state['folder']} and {state['tempo_folder']}", evidence=state)]
    # The TEMPO tables are the hrrrv5 suite's too, and counted in that line; a start's two months are not known here
    # once some are on the machine.
    waiting = state["small"][2] + (0 if months else 2 * state["month_bytes"])
    return [Finding(subject, INFO, "not here yet: " + "; ".join(missing) + ". The first gfs_v17 forecast downloads what "
                    "its start needs, before it takes the card",
                    evidence={**state, **({"to_download": waiting, "what": "gfs_v17 tables"} if waiting else {})},
                    remedy="woof hex physics-resources fetch --cycle YYYY-MM-DDTHH   # the start's date and hour")]


def check_first_downloads(findings: list[Finding]) -> list[Finding]:
    """What the first runs still download here, in one line, and whether the disk holds it.

    THE BREAKAGE (0.7.13): each download was announced by the run that needed it, some while it held the card, and
    nothing said what the whole of a first forecast fetches."""

    from shutil import disk_usage

    waiting = [f.evidence for f in findings if f.evidence.get("to_download")]
    total = sum(row["to_download"] for row in waiting)
    needed = total + sum(row.get("unpacked_bytes", 0) for row in waiting)
    found = []
    if waiting:
        parts = ", ".join(f"{row['what']} {row['to_download'] / 1e6:,.0f} MB" for row in waiting)
        words = f"{parts}; each once, by the first run that needs it"
        found.append(Finding("still to download", INFO, words, brief=words))
    place = Path.home()
    try:
        from woof import rustwx_static
        place = Path(rustwx_static.default_geog_root() or place)
    except ImportError:
        pass
    while not place.exists() and place != place.parent:
        place = place.parent
    free = disk_usage(place).free
    words = f"{free / 1e9:,.0f} GB free at {place}"
    if free < needed:
        words += f"; the downloads above take {needed / 1e9:,.0f} GB"
        found.append(Finding("free disk", MISSING, words, required=True, brief=words,
                             remedy="  # free some space there, or put the land and terrain data on another disk\n"
                                    "  export GPUWM_WPS_GEOG=/path/on/another/disk/WPS_GEOG"))
    else:
        found.append(Finding("free disk", VERIFIED, words, brief=words))
    return found


def _ran(check, *arguments) -> list[Finding]:
    """One check's findings, or one line saying that it stopped.

    THE BREAKAGE (0.7.13): an exception in one check, such as an import that needs woof where woof is missing, ended
    the whole report in a traceback."""

    try:
        return check(*arguments)
    except Exception as error:  # noqa: BLE001 - the report outlives what it reports on
        subject = getattr(check, "__name__", "check").removeprefix("check_").replace("_", " ")
        return [Finding(subject=subject, status=WARN, detail=f"not checked: {type(error).__name__}: {error}")]


def collect() -> list[Finding]:
    """Every finding, in the order a reader should meet them."""

    findings: list[Finding] = []
    for check in (check_interpreter, check_python_dependencies, check_physics_seam, check_cards, check_gpu_runtime,
                  check_gpu_packages, check_gpu_architecture, check_kernel_pack, check_engines, check_assets,
                  check_geography, check_suite_geography, check_on_demand_assets, check_host_memory,
                  check_physics_resources, check_hrrrv5_downloads, check_gfs_v17_downloads):
        findings.extend(_ran(check))
    findings.extend(_ran(check_first_downloads, findings))
    return findings


def blocking_gaps(findings: list[Finding]) -> list[Finding]:
    """The findings that make the exit status 1.  The rule, stated once."""

    return [f for f in findings if f.status == MISSING and f.required]


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------
_LABEL = {
    VERIFIED: "OK      ",
    PRESENT: "PRESENT ",
    MISSING: "MISSING ",
    INFO: "INFO    ",
    WARN: "WARN    ",
}


#: The README's first forecast, word for word; READY prints it with the globe the card can hold.  THE BREAKAGE (0.7.15
#: before its release): READY printed a forecast of the newest cycle into the same work folder, and the README's own line
#: after it was refused there ("an earlier forecast in this work folder already wrote frames").
FIRST_FORECAST = ("woof hex global --row global-120km --cycle 2026-11-30T12 --hours 1 --history-every-minutes 60 "
                  "--work-dir quickstart --physics-suite gfs_v17 --skip score --skip export")


def _first_forecast() -> str:
    """The README's first forecast, on the globe this machine's largest card holds."""

    km, _ = first_globe(max((card.memory_bytes for card in cards.installed_cards()), default=0))
    return FIRST_FORECAST.replace("--row global-120km ", f"--row global-{km}km ")


def verdict(findings: list[Finding]) -> list[str]:
    """The report's first two lines: ready or not, and what to type next.

    THE BREAKAGE (0.7.13): forty lines and a last one, "Every check passed", on a machine that had no card, no CuPy or
    no geography."""

    stops = blocking_gaps(findings)
    steps = [f for f in findings if f.next_step]
    if stops:
        first = f"NOT READY: {len(stops)} problem{'s stop' if len(stops) > 1 else ' stops'} a forecast on this machine"
        after = " && ".join(stops[0].commands())
    elif steps:
        first = "ONE STEP LEFT before the first forecast: the land and terrain data"
        after = " && ".join(steps[0].commands())
    elif _no_local_gpu():
        first, after = "READY to prepare, render and size forecasts; no card is used here (WOOF_HEX_NO_LOCAL_GPU)", ""
    else:
        first, after = "READY: this machine can run a forecast", _first_forecast()
    return [f"woof hex doctor: {first}"] + ([f"  next: {after}"] if after else [])


def render(findings: list[Finding], *, explain: bool) -> str:
    """The verdict, then one screen: what is wrong, this machine, and what will download; or, with ``explain``, every
    finding with its evidence and its whole remedy."""

    lines = verdict(findings)
    if explain:
        for finding in findings:
            lines += ["", f"{_LABEL.get(finding.status, finding.status)}{finding.subject}", f"          {finding.detail}"]
            lines += [f"          {key}: {value}" for key, value in sorted(finding.evidence.items())]
            if finding.remedy:
                lines += ["", *finding.remedy.splitlines()]
        return "\n".join(lines)
    stops = blocking_gaps(findings)
    shown = [f for f in findings if f.brief or f.status in (MISSING, WARN)]
    alike: dict[tuple, list[Finding]] = {}      # pieces with one state and one fix are one line
    for finding in sorted(shown, key=lambda f: f not in stops):
        # Every command of the fix.  THE BREAKAGE (0.7.13): only the first was printed, so a fix that removes one CuPy
        # and installs another left the machine with none.
        commands = " && ".join(finding.commands()) if finding.status in (MISSING, WARN) else ""
        alike.setdefault((finding.status, finding.brief or finding.detail, commands), []).append(finding)
    for (status, words, commands), group in alike.items():
        names = ", ".join(f.subject.partition(" (")[0] for f in group) if len(group) > 1 else group[0].subject
        fix = f"  -> {commands}" if commands and f"  next: {commands}" not in lines else ""
        lines.append(f"{_LABEL.get(status, status)}{names}: {words}{fix}")
    rest = len(findings) - len(shown)
    if rest:
        lines.append(f"{_LABEL[VERIFIED]}{rest} other check{'s' if rest > 1 else ''}")
    lines.append("woof hex doctor --explain prints every check with its evidence and its whole fix.")
    return "\n".join(lines)


def add_doctor_parser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "doctor",
        help="report what this install can reach, and the command for each gap",
        description=(
            "Check the runtime estate this distribution needs and cannot "
            "carry: the Python dependencies, the physics seam, the CUDA "
            "lane, and the Rust engines the front doors drive.  Every gap "
            "prints the command that closes it."
        ),
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="print the evidence and the whole pasteable remedy for each finding",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the findings as JSON instead of the text report",
    )
    parser.set_defaults(handler=run_doctor)


def run_doctor(arguments: argparse.Namespace) -> int:
    from .assets import inspection_only
    with inspection_only():
        findings = collect()
    if getattr(arguments, "json", False):
        print(
            json.dumps(
                {
                    "distribution": DISTRIBUTION_NAME,
                    "findings": [finding.as_dict() for finding in findings],
                    "verdict": verdict(findings)[0].partition(": ")[2],
                    "next": (verdict(findings)[1:] or [""])[0].partition(": ")[2],
                    "blocking": [
                        finding.subject for finding in blocking_gaps(findings)
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(render(findings, explain=getattr(arguments, "explain", False)))
    return 1 if blocking_gaps(findings) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="woof hex doctor")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--json", action="store_true")
    return run_doctor(parser.parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "Finding",
    "INFO",
    "MISSING",
    "PRESENT",
    "VERIFIED",
    "add_doctor_parser",
    "blocking_gaps",
    "collect",
    "main",
    "render",
    "run_doctor",
    "verdict",
]

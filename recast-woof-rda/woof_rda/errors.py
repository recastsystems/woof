"""Standardized exit codes and refusal exceptions for WOOF-RDA."""
from __future__ import annotations

EXIT_OK = 0
EXIT_REFUSED_INPUT = 3
EXIT_MISSING_DATA = 4
EXIT_INSUFFICIENT_VRAM = 5
#: The analysis subprocess: the window was unstable at its step. The driver runs it again at a shorter one.
EXIT_WINDOW_UNSTABLE = 6


class RefusedInputError(ValueError):
    """Invalid input, schema violation, out-of-CONUS domain, xtime mismatch, or policy refusal (rc=3)."""

    exit_code = EXIT_REFUSED_INPUT


class MissingDataError(FileNotFoundError):
    """Missing mesh receipt, init/LBC files, observations, bridges, or radar coverage (rc=4)."""

    exit_code = EXIT_MISSING_DATA


class InsufficientVramError(RuntimeError):
    """Insufficient GPU VRAM or --max-vram-gib below required floor (rc=5)."""

    exit_code = EXIT_INSUFFICIENT_VRAM


class InsufficientHostMemoryError(MemoryError):
    """The adjoint tape would use more host memory than the machine (or its memory cgroup) has left (rc=5)."""

    exit_code = EXIT_INSUFFICIENT_VRAM


class CycleTerminated(RuntimeError):
    """Raised on SIGTERM/SIGHUP/SIGINT so a stopped cycle cleans up children, scratch, and locks."""

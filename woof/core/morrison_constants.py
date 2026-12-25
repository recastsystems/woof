"""WRF Morrison dense-ice constants selected by ``morr_rimed_ice``.

WRF v4.6.1 Registry ``Registry.EM_COMMON:2663-2666`` defaults the scalar
``&physics`` option to 1 (hail).  ``MORR_TWO_MOMENT_INIT`` selects AG/BG and
RHOG at ``phys/module_mp_morr_two_moment.F:337-382`` and derives CG from
RHOG at :404-411.  Keep that branch in one CPU-only module so the model,
reflectivity diagnostic, and independent NumPy mirror consume one selection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RimedIceConstants:
    """Morrison fall-speed and mass-size constants for dense ice."""

    ag: float
    bg: float
    rhog: float

    @property
    def cg(self) -> float:
        """Mass-size coefficient ``CG = RHOG * PI / 6`` (WRF :410)."""
        return self.rhog * math.pi / 6.0


_GRAUPEL = RimedIceConstants(ag=19.3, bg=0.37, rhog=400.0)
_HAIL = RimedIceConstants(ag=114.5, bg=0.5, rhog=900.0)


def rimed_ice_constants(morr_rimed_ice: int = 1) -> RimedIceConstants:
    """Return WRF's graupel (0) or hail (1) Morrison constants."""
    if morr_rimed_ice == 0:
        return _GRAUPEL
    if morr_rimed_ice == 1:
        return _HAIL
    raise ValueError(
        "morr_rimed_ice must be 0 (graupel) or 1 (hail, WRF default), "
        f"got {morr_rimed_ice!r}.")


#: The unit's driver scratch (woof/core/morrison.py apply; CPU-only here
#: so the VRAM registry can price it without importing CuPy): the WORK
#: stack's plane count (kernels/morrison.cu MO_NWORK), the plane holding
#: the scheme's temperature (MO_T3D, WRF's T1D after the final loop), the
#: (nz, ny, nx) preparation slots, the chunked WORK slot and the int32
#: column slot.
NWORK = 21
WORK_T3D = 12
SCRATCH_VOLUME_SLOTS = ("morr_theta", "morr_rho", "morr_pii", "morr_dz")
SCRATCH_WORK_SLOT = "morr_work"
SCRATCH_INT_SURFACE_SLOTS = ("morr_ltrue",)


#: The WORK stack one Morrison call of a forecast step may always hold: 128 MiB.
#: A call's sedimentation is as long as its slowest column, so a card half filled by a call costs what a full one
#: costs.  At WRF's one-volume blocks (ceil(ncol / NWORK) columns, 21 calls) a 340 x 260 x 49 domain at 12 km spent
#: more than half its step here: 99 ms a step against 47 at 128 MiB (3 calls), 42 at 256 and 40 whole, on an RTX PRO
#: 6000, every output value the same (21 Dec 2026).  The u2 user shape (156 x 136 x 50) had shown it before: 12.7 ms
#: a step against 0.37 for one launch (WOOF 1.1 final canary).
#: The budget is not larger, because the stack is memory a domain must have: at 256 MiB the headline domain stopped
#: fitting its 16 GB card resident.
WORK_FLOOR_BYTES = 128 * 1024 * 1024


def work_chunk_columns(ncol: int, nz: int | None = None) -> int:
    """Columns per Morrison call in a forecast step.

    ceil(ncol / NWORK), and never fewer than :data:`WORK_FLOOR_BYTES`
    holds when ``nz`` is given (the forecast's own calls); never more than
    ``ncol``.

    The WORK stack holds NWORK (nz, columns) planes for the columns of one
    call.  Sized for the whole domain it is NWORK volumes, the breakage
    this chunking prevents: carried at full size, the WRF transcription's
    WORK stack added 19 volumes of VRAM to the door-default microphysics
    (+186 MB on the d01 itemization fixture), and domains the card had
    held stopped fitting.  Chunked, WORK is 128 MiB, or one volume plus
    NWORK * nz values where that is more, or the domain's whole stack where
    that is less.  WRF's columns are independent: a column's words do not
    depend on its chunk (tests/test_morrison_regime_oracle.py grades the
    chunked call against WRF).
    """
    ncol = int(ncol)
    if ncol < 1:
        raise ValueError(f"ncol must be positive, got {ncol}")
    chunk = -(-ncol // NWORK)
    if nz is not None:
        nz = int(nz)
        if nz < 1:
            raise ValueError(f"nz must be positive, got {nz}")
        chunk = max(chunk, WORK_FLOOR_BYTES // (NWORK * nz * 4))
    return min(chunk, ncol)


def work_slot_shape(nz: int, ncol: int) -> tuple[int]:
    """The flat ``morr_work`` scratch shape for a domain's chunked call."""
    return (NWORK * int(nz) * work_chunk_columns(ncol, nz),)


__all__ = ["RimedIceConstants", "rimed_ice_constants", "NWORK", "WORK_T3D",
           "SCRATCH_VOLUME_SLOTS", "SCRATCH_WORK_SLOT",
           "SCRATCH_INT_SURFACE_SLOTS", "WORK_FLOOR_BYTES", "work_chunk_columns",
           "work_slot_shape"]

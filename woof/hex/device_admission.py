"""The ONE device-memory admission surface for the v8.4.1 CUDA lane.

Every "will this mesh fit this card?" decision in the project answers from
this module: the forecast door's ``--preflight`` verdict, the door's real-run
admission, and the driver's own floor (``MIN_FREE_DEVICE_BYTES``, rebound per
mesh by ``src/hexcore/drivers/mpas_mesh_binding.py``) all call :func:`required_free_bytes`
with the same model, so they agree to the byte -- and therefore to the cell.
Before this module existed the door predicted from a measured affine row
while the driver held a separate linear floor scaled from an asserted 24 GiB
constant; a card between the two answers passed one gate and died on the
other, which is the concrete breakage a single surface prevents.

THE MODEL HAS A SHAPE NOW, AND THE SHAPE IS NOT A LINE (2026-08-27).
--------------------------------------------------------------------

Every row this module has ever shipped was ``fixed + slope * cells``.  That
form was refuted by measurement, not by argument:

* Across five full-physics forecast-door runs on placed variable-resolution
  meshes the affine row's error spanned **+3.89 % to -6.76 %**, and one mesh
  with 15,343 MORE cells peaked 318 MiB LOWER.  A function linear in cell
  count cannot do that.
* One of those runs (``v6.75.112676``) peaked **96 MiB past its own
  ``required_free``** -- the flat 512 MiB headroom did not cover it.
* On the limited-area path the affine row over-predicted every one of five
  concentric culls by 1.2-1.9 GiB: 4,440 -> 15,755 cells (3.5x) moved the
  measured peak only 5,552 -> 7,728 MiB (1.39x).

The per-allocation ledger (``tools/device_memory_ledger/``) says why,
and the arithmetic below reproduces its measured block sizes exactly.  The
process footprint is

    peak(cells, card) = core(card, configuration)
                      + SUM over tiled workspaces of ws(min(cells, tile(card)))
                      + bytes_per_cell * cells

THE TILED WORKSPACES ARE THE MISSING TERM.  Three physics kernels keep their
column arrays in a GLOBAL device workspace sized to the threads the CARD can
hold in flight, capped by the mesh -- ``min(cells, tile)``.  Below the tile
the term is proportional to cells; above it the term is CONSTANT.  That knee
is the shape a line cannot have, and the tiles are large enough to matter:

    Grell-Freitas  gf.py::gf_tile_columns    tile = SMs x 4 x 64
    YSU            ysu.py::ysu_tile_columns  tile = SMs x 16 x 32
    RRTMG SW/LW    rrtmg_lw.py::batch_column_chunk
                                             chunk = quantised(resident
                                             threads / g-points), ceiling

On the 170 SM part the knees are 43,520 cells (GF) and 87,040 cells (YSU).
Both published fit meshes straddle them: ``x1.40962`` sits BELOW both and
``x4.163842`` ABOVE both, so the affine fit charged the tile growth between
them as if it were per-cell.  That is where 2,167 B of the retired row's
98,748 B/cell slope came from, and it is why the retired row over-predicts
every small mesh and every limited-area cull.

MEASURED PROOF THE TILE ARITHMETIC IS THE RIGHT ARITHMETIC.  The per-allocation ledger
records each site's largest single allocation at both meshes.  Every site in
the model scales exactly 4.00x with the 4x cell count EXCEPT three, and the
formulas above reproduce all three to the byte:

    site                          x1 MiB     x4 MiB   ratio   this module
    woof/core/gf.py (workspace)  1,262.0    1,338.8  1.06    641/680 blocks
    woof/core/ysu.py (workspace)   157.6      334.7  2.12    1,281/2,720
    woof/core/rrtmg_sw.py (wk_d) 1,745.6    1,745.6  1.00    2,048 columns

THE PEAK CHANGES SCHEME WITH MESH SIZE, which is the same finding from the
other side.  At 40,962 cells the largest thing live at the global peak is the
RRTMG shortwave ``spcvmc`` workspace -- one mesh-independent 1,830,420,480 B
block.  At 151,649 and 163,842 cells the peak instant is in the dycore and
that block is not live at it at all.  A single line through one radiation-set
point and one dycore-set point describes neither regime.

WHAT THE MARGIN ABSORBS, BY NAME (the gate law, 2026-08-16).
---------------------------------------------------------------

The retired 512 MiB headroom named nothing and failed by 96 MiB.  This model
carries a margin with two named, measured components and no padding:

1. **Arena placement of the largest mesh-independent block.**  There is no
   arena in this project: allocation goes to CuPy's default ``MemoryPool``,
   whose high-water is the set of blocks it has had to ``cudaMalloc``, not
   the peak live set.  Whether the 1,745.6 MiB shortwave workspace is
   servable from the pool's free list at the instant radiation runs depends
   on the arena layout, and the layout depends on the exact byte sizes of
   every per-cell array allocated before it.  This is MEASURED, twice, on an
   idle card: freeing 38.4 MiB EARLIER in the run moved ``x1.40962``'s pool
   high-water from 5,404.5 to 7,111.7 MiB -- **a 1,707.2 MiB rise from a
   38 MiB saving**, because that block stopped being servable from the free
   list (``STATE.md``, the construction-diagnostic hold).  The margin is that
   block, priced at the card's own chunk width: 1,745.6 MiB on a 170 SM
   part, 872.8 MiB on a 68 or 70 SM part.  The concrete breakage: a card
   admitted without it dies inside the CuPy allocation at the first
   radiation call, minutes into a run.
2. **Instrument convention.**  The fitted rows are per-process
   ``nvidia-smi``; the door faces whole-device free memory.  Measured side by
   side, the two conventions differ by 11.2 MiB (x4 arm) and 0.75 MiB
   (graded arm).  The margin carries the larger.

Nothing else is in the margin.  If a term is not measured it is not here.

PER-CARD ROWS, AND WHY ONE SHARED ROW WAS A DEFECT.
-----------------------------------------

The retired module carried :data:`CARD_TIER_ROWS` and **nothing ever read
it**: ``forecast_door._resolve_model`` returned the 170 SM row unless the
user typed ``--device-fixed-mib`` and ``--device-bytes-per-cell`` by hand.
So the 10 GiB desktop was priced with a 32 GiB card's fixed term and refused
``x1.40962`` and ``v15.150.38857`` -- two meshes it had been MEASURED running
with 2,244 MiB to spare.  That is the borrowed-row defect.  The door now reads the card's
multiprocessor count at decision time and selects or derives its row, so a
card that was never measured still gets its own arithmetic.

A DERIVED row is not a measured one and says so.  It scales the reference
card's core by the two mechanisms that are known and measured to scale with
the card -- the CUDA local-memory backing store (per-context, sized to the
widest launched frame times resident threads) and the radiation chunk width
-- and it lands CONSERVATIVE on both cards that have their own measurement:
+182.7 MiB on the 70 SM part and +490.8 MiB on the 68 SM part, both
over-predictions.  Direction matters more than magnitude for a gate.

CONFIGURATIONS ARE DATA, NOT CODE PATHS (the arbitrary acceptance test).
------------------------------------------------------------------------

The global and limited-area paths build different device stacks -- the
regional one carries a padded atmosphere, two levels of lateral-boundary
state and 22 more kernels -- so they carry different cores.  They are two
rows of one table, not two functions.  Adding a card or a configuration is a
row; it is never a new branch.

STATED LIMITS, ON PAGE ONE OF THE MODULE.
-----------------------------------------

* The limited-area core is an ENVELOPE, not a fit: the per-allocation
  instrument has never been run on a regional mesh, so the core is the
  largest residue over five whole-device forecast-door samples.  One per-allocation ledger
  arm on a cull replaces it.
* The 16 GiB and 10 GiB cores were measured at hex ``5252421``, not at the
  merged tip, and carry :data:`PIN_RESTATEMENT_BYTES` for it.
* Every measurement in this module is 55 vertical levels, float32, WSM6 + GF
  + YSU + YSU-GWDO + revised-MO + NoahMP + cloud fraction + legacy RRTMG.
  The tiled-workspace terms are functions of ``nz``; nothing else here is.
* The four-swath spread that opened this lane is EXPLAINED IN MECHANISM but
  NOT SEPARATED IN MEASUREMENT: the four runs share card, pin, timestep,
  schedule and radiation cadence, so arena placement is the only candidate
  left standing, and no A/B on those four meshes has been run to prove it.

This module is stdlib-only at import, deliberately: the forecast door
imports it before any refusal, on boxes with no CUDA lane at all.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Mapping, Sequence

#: The largest harmonic degree a stochastic pattern is summed to: the m diagonal stays inside double range at every
#: latitude (its smallest needed value is about 10**(-0.16 * degree)).  It holds lengths down to about 15 km.
#: THE BREAKAGE THIS PREVENTS (22 Dec 2026): the cap was 512, and a run that asked for a 10 km pattern got one of
#: 25 km (20 km: 27 km; 30 km: 32 km) with nothing said.
MAX_DEGREE = 1800

__all__ = [
    "CARD_TIER_ROWS",
    "ROLLBACK_ARMED_BYTES_PER_CELL",
    "STACK_RESTATEMENT_BYTES_PER_CELL",
    "CONVENTION_MARGIN_BYTES",
    "CardProfile",
    "DEFAULT_HEADROOM_BYTES",
    "FLOOR_DERIVATION",
    "FOOTPRINT_MODEL",
    "FootprintModel",
    "GRELL_FREITAS_WORKSPACE",
    "KNOWN_CARDS",
    "MIB",
    "MODEL_VERTICAL_LEVELS",
    "NATIVE_MESH_CELLS",
    "PIN_RESTATEMENT_BYTES",
    "REFERENCE_CARD",
    "RETIRED_AFFINE_ROW_20260826",
    "RETIRED_CARD_TIER_ROWS_20260826",
    "RETIRED_FLAT_HEADROOM_BYTES",
    "RETIRED_LINEAR_FLOOR_BYTES",
    "RETIRED_ROW_20260825",
    "SHAPED_ROWS",
    "ShapedFootprintModel",
    "TiledWorkspace",
    "YSU_WORKSPACE",
    "card_profile_from_attributes",
    "model_for_card",
    "native_device_floor_bytes",
    "radiation_chunk_columns",
    "required_free_bytes",
    "MPAS_ROUTE_RUN_PEAKS",
    "PHYSICS_ROUTES",
    "ROUTE_RUN_MARGIN",
    "MPAS_MEMBER_ROWS",
    "MESH_KINDS",
    "MESH_KIND_ENV",
    "GLOBE_MESH_KINDS",
    "VR_GLOBE_MESH_KIND",
    "co_tenancy_table",
    "roster_mesh_kind",
    "mpas_member_increment_bytes",
    "mpas_rank_card_bytes",
    "RouteRunPeak",
    "STRICT_RADIATION_ROWS",
    "StrictRadiationRow",
    "strict_numerics_extra_bytes",
    "gfs_v17_step_one_copy_bytes",
    "gfs_v17_step_one_copy_price_words",
    "route_required_free_bytes",
    "route_peak_rows",
    "route_run_curve_mib",
    "harmonic_basis_bytes",
    "retired_affine_row_floor_bytes",
    "retired_converged_row_floor_bytes",
    "retired_linear_floor_bytes",
    "row_key",
    "shortwave_workspace_bytes",
    "tier_model",
]

MIB = 1024**2


#: The kinds of mesh the co-tenancy and member rows are keyed on: a quasi-uniform globe, a regional cull (it has
#: lateral boundaries), and a variable-resolution globe (the zoom globe and drawn meshes: one globe with no boundaries,
#: its cells gathered in a fine region, so its time per cell and memory per cell are not a quasi-uniform globe's).
GLOBAL_MESH_KIND = "global"
POINT_CULL_MESH_KIND = "point-cull"
VR_GLOBE_MESH_KIND = "vr-globe"
MESH_KINDS = (GLOBAL_MESH_KIND, POINT_CULL_MESH_KIND, VR_GLOBE_MESH_KIND)
#: The kinds with no lateral boundaries: a member of either is priced on the globe's footprint rows.
GLOBE_MESH_KINDS = frozenset({GLOBAL_MESH_KIND, VR_GLOBE_MESH_KIND})
#: The ensemble door (``global_ensemble.run_forecasts``) names the kind of mesh in each group's environment, so the
#: forecast process's own roster admission prices its members on the rows the planner read (:func:`roster_mesh_kind`).
MESH_KIND_ENV = "WOOF_HEX_ENSEMBLE_MESH_KIND"


def roster_mesh_kind(*, has_boundaries: bool) -> str:
    """The kind of mesh a forecast roster's members are priced on: the kind the ensemble door named
    (:data:`MESH_KIND_ENV`) when it agrees with the members' boundaries, else "point-cull" with boundaries and
    "global" without, as before.

    THE BREAKAGE IT PREVENTS (E2c, 10 Dec 2026): a zoom-globe group was planned on the "vr-globe" rows while the
    forecast process's roster admission read "global" for any mesh without boundaries, so the two admissions could
    read different member rows and disagree (the planner packs N members, the runtime refuses and the group is split)."""
    named = os.environ.get(MESH_KIND_ENV, "").strip()
    if named in MESH_KINDS and (named == POINT_CULL_MESH_KIND) == bool(has_boundaries):
        return named
    return POINT_CULL_MESH_KIND if has_boundaries else GLOBAL_MESH_KIND


@dataclass(frozen=True)
class CoTenancyRow:
    """Resident-member limit for one kind of mesh up to a size, on cards of at least a size."""

    mesh_kind: str
    maximum_cells: int
    maximum_levels: int
    minimum_card_bytes: int
    maximum_members: int
    #: The run the row rests on: card, mesh, suite, members side by side against one after another (wall per member,
    #: seconds per forecast hour while stepping) and peak card MiB.  Empty on the older rows, which name theirs in a
    #: comment.
    receipt: str = ""
    #: The physics suite the row was measured on; None covers any suite (the older rows).  A row measured on one
    #: suite packs only that suite's members: another suite's time and memory per member differ.
    suite: str | None = None


# These are scheduling limits, not measured footprint fits. Admission still
# charges the full existing solo floor for EVERY member, with no sharing credit.
CO_TENANCY_ROWS = (
    CoTenancyRow("point-cull", 50_000, 55, 0, 1),
    CoTenancyRow("point-cull", 50_000, 55, 16 * 1024**3, 2),
    CoTenancyRow("point-cull", 50_000, 55, 32 * 1024**3, 3),
    CoTenancyRow("point-cull", 50_000, 55, 64 * 1024**3, 4),
    # A 3 km regional cull on the RRFS producer's 59 levels (hrrrv5), measured on the REFS member case (30,120 cells,
    # RTX 5090; MPAS_REGIONAL_HRRRV5_ROW).  The thresholds sit under the nameplate sizes as the global rows' do.
    CoTenancyRow("point-cull", 30_120, 59, 0, 1),
    CoTenancyRow("point-cull", 30_120, 59, 15 * 1024**3, 2),
    CoTenancyRow("point-cull", 30_120, 59, 30 * 1024**3, 3),
    # Global quasi-uniform meshes up to the 30 km x1.655362 (B5, the resident global ensemble).  The card
    # thresholds sit under the nameplate sizes (a 32 GB RTX 5090 reports 31.8 GiB) so each card class
    # gets its row; the floor sum below is what keeps a group inside the card's memory.
    CoTenancyRow("global", 655_362, 55, 0, 1),
    CoTenancyRow("global", 655_362, 55, 15 * 1024**3, 2),
    CoTenancyRow("global", 655_362, 55, 30 * 1024**3, 3),
    CoTenancyRow("global", 655_362, 55, 60 * 1024**3, 4),
)
#: ``(smallest card, members)`` for a mesh no row above covers: the counts the measured rows take on that card, on 30,120
#: cells and on 655,362.  The members' priced memory (:func:`co_tenancy_limits`) is what holds a larger mesh to fewer.
#: THE BREAKAGE THIS PREVENTS: a 3 km region of 120,453 cells and a zoom globe of 163,522 ran one member after another on
#: every card, because the table had no run of either size between the two it had.
#: A mesh of more levels than any row (:data:`CO_TENANCY_LEVELS`) stays at one: the footprint prices were measured up to it.
CO_TENANCY_LEVELS = 59
CO_TENANCY_CARDS = ((60 * 1024**3, 4), (30 * 1024**3, 3), (15 * 1024**3, 2), (0, 1))


def co_tenancy_table(*, mesh_kind: str, cells: int, levels: int, card_bytes: int, suite: str | None = None) -> int:
    """The table's resident-member limit: the largest of the rows of this kind of mesh that cover the mesh (cells,
    levels), the card (its size) and the suite (a row with no suite covers any). A mesh no row covers takes its card's
    count (:data:`CO_TENANCY_CARDS`), and the priced memory decides below it; one member above the measured levels."""
    rows = [row for row in CO_TENANCY_ROWS if row.mesh_kind == mesh_kind
            and int(cells) <= row.maximum_cells and int(levels) <= row.maximum_levels
            and row.suite in (None, suite)]
    if not rows and int(levels) > CO_TENANCY_LEVELS:
        return 1
    if not rows:
        return next(members for smallest, members in CO_TENANCY_CARDS if int(card_bytes) >= smallest)
    return max((row.maximum_members for row in rows if int(card_bytes) >= row.minimum_card_bytes), default=1)


def co_tenancy_limits(*, mesh_kind: str, cells: int, levels: int, card_bytes: int, free_bytes: int,
                      solo_required_bytes: int, member_additional_bytes: Sequence[int] = (),
                      member_increment_bytes: int | None = None, suite: str | None = None) -> tuple[int, int]:
    """``(table limit, memory limit)`` for resident members of one mesh on one card.

    The ONE pricing both the ensemble planner (``global_ensemble.group_limit``) and the runtime
    (:func:`admit_co_tenancy`) decide on.  Each member is charged its full solo floor plus its own
    additional allocations (the stochastic arrays); the largest such member sets the memory limit.
    THE BREAKAGE THIS PREVENTS (RTX 5090, 60 km x1.163842 GEFS members 1-2, 2026-10-20): the planner
    read only the table (3 per 32 GB card) while the runtime charged 14.68 GB solo + 4.97 GB stochastic per
    member, so every first group was refused and split; the refusal also printed "memory limit 2" because it
    divided by the solo floor alone, when only 1 member fits.
    """
    table = co_tenancy_table(mesh_kind=mesh_kind, cells=cells, levels=levels, card_bytes=card_bytes, suite=suite)
    extra = max(member_additional_bytes, default=0)
    if member_increment_bytes is not None:
        # The first member pays its solo price, each further member the measured increment (MPAS_MEMBER_ROWS).
        if free_bytes < solo_required_bytes + extra:
            return table, 0
        return table, 1 + (free_bytes - solo_required_bytes - extra) // (int(member_increment_bytes) + extra)
    per_member = solo_required_bytes + extra
    return table, free_bytes // per_member


def admit_co_tenancy(*, mesh_kind: str, cells: int, levels: int,
                     members: int, card_bytes: int, free_bytes: int,
                     solo_required_bytes: int,
                     member_additional_bytes: tuple[int, ...] = (),
                     member_increment_bytes: int | None = None, suite: str | None = None) -> dict[str, Any]:
    """Refuse before construction rather than OOM at a member's radiation step.

    ``member_increment_bytes`` (MPAS suite groups, :data:`MPAS_MEMBER_ROWS`): every member after the first is
    charged this measured increment instead of a whole solo floor."""
    values = (cells, levels, members, card_bytes, free_bytes, solo_required_bytes)
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("co-tenancy needs positive integer dimensions and memory sizes")
    if member_additional_bytes and (len(member_additional_bytes) != members or
            any(type(value) is not int or value < 0 for value in member_additional_bytes)):
        raise ValueError("additional allocations need one nonnegative byte count per member")
    limit, memory_limit = co_tenancy_limits(
        mesh_kind=mesh_kind, cells=cells, levels=levels, card_bytes=card_bytes, free_bytes=free_bytes,
        solo_required_bytes=solo_required_bytes, member_additional_bytes=member_additional_bytes,
        member_increment_bytes=member_increment_bytes, suite=suite)
    additional = sum(member_additional_bytes)
    if member_increment_bytes is None:
        required = members * solo_required_bytes + additional
        priced = f"{solo_required_bytes} solo"
        basis = "sum of full solo admission floors; no unmeasured sharing credit"
    else:
        required = solo_required_bytes + (members - 1) * int(member_increment_bytes) + additional
        priced = f"{solo_required_bytes} solo for the first + {int(member_increment_bytes)} measured increment"
        basis = ("first member's solo floor + the measured per-member increment for each further member "
                 "(device_admission.MPAS_MEMBER_ROWS, +ROUTE_RUN_MARGIN)")
    # 0.7.3: only the memory price refuses.  The table (CO_TENANCY_ROWS) is a scheduling default, "not measured
    # footprint fits"; a caller who asks for more members than it lists is admitted when the priced memory holds them.
    if members > limit and required <= free_bytes:
        print(f"woof hex: co-tenancy: {members} members on one card is above the scheduling table's {limit} for this "
              f"mesh; the priced memory holds them ({required} of {free_bytes} bytes free)", flush=True)
    if required > free_bytes:
        raise MemoryError(
            f"co-tenancy refuses {members} members: table limit {limit}, "
            f"memory limit {memory_limit} at {priced} + "
            f"{max(member_additional_bytes, default=0)} additional bytes per member, "
            f"required {required} bytes, available {free_bytes} bytes, "
            f"shortfall {max(0, required - free_bytes)} bytes; prevents "
            "CUDA out-of-memory during resident-member construction or the "
            "first radiation workspace allocation; reduce members per card")
    return {"mesh_kind": mesh_kind, "cells": cells, "levels": levels,
            "members": members, "maximum_members": min(limit, memory_limit),
            "table_maximum_members": limit,
            "memory_limited_members": memory_limit,
            "solo_required_bytes": solo_required_bytes,
            "required_free_bytes": required, "measured_free_bytes": free_bytes,
            "measured_total_bytes": card_bytes,
            "member_additional_bytes": list(member_additional_bytes),
            "member_increment_bytes": member_increment_bytes,
            "basis": basis}


def harmonic_basis_bytes(cells: int, degree: int) -> int:
    """Exact float32 basis allocation for a closed spherical Voronoi mesh.

    Euler's formula gives nVertices = 2*nCells - 4 on the trivalent dual.
    MeshHarmonics stores all cell and vertex harmonics, excluding degree zero.
    This prices an allocation, not a measured stochastic peak-memory fit.
    """
    if type(cells) is not int or cells < 4:
        raise ValueError("a closed spherical Voronoi mesh needs at least four cells")
    if type(degree) is not int or not 1 <= degree <= MAX_DEGREE:
        raise ValueError(f"harmonic degree must be 1..{MAX_DEGREE}")
    return (3*cells - 4) * ((degree + 1)**2 - 1) * 4


def stochastic_array_ledger(cells: int, levels: int, degree: int, *,
                            extra_scales: int = 0, skeb: bool = False, two_ramps: bool = False) -> dict[str, int]:
    """Logical array floor for one stochastic member on a mesh. ``two_ramps``: SPPT and the backscatter have height
    weights of their own near the ground.

    Patterns are synthesised on the fly (no stored harmonic basis), so the
    mesh resource holds coordinates, topology and recurrence tables. Counts
    retained mesh/member arrays and the named forcing arrays live at the
    tendency-write kernels. These are allocation shapes, not a measured peak:
    construction scratch, intermediate expression outputs, reduction
    workspaces and allocator placement remain unpriced. No mesh data or GPU
    context is needed to evaluate this stdlib-only sum.
    """
    if type(cells) is not int or cells < 4:
        raise ValueError("a spherical Voronoi mesh needs at least four cells")
    if type(degree) is not int or not 1 <= degree <= MAX_DEGREE:
        raise ValueError(f"harmonic degree must be 1..{MAX_DEGREE}")
    if type(levels) is not int or levels < 1:
        raise ValueError("stochastic levels must be a positive integer")
    if type(extra_scales) is not int or extra_scales < 0:   # 0.7.3: no five-scale cap
        raise ValueError("stochastic extra scales must be 0..5")
    if type(skeb) is not bool:
        raise ValueError("stochastic skeb must be logical")
    vertices, edges = 2*cells-4, 3*cells-6
    points, modes, processes = cells+vertices, (degree+1)**2-1, 1+extra_scales
    arrays = dict(
        harmonic_recurrence_tables=8*modes,
        mesh_coordinates=16*points,
        mesh_mode_degrees=8*modes,
        mesh_topology=16*edges+12*vertices,
        mesh_geometry=4*cells+12*edges,
        member_tapers=4*levels*points,
        member_moisture_metric=4*levels*cells,
        member_spectral_coefficients=12*modes*processes,
        member_spectral_weights=4*modes*processes,
        member_pattern_outputs=12*points*processes,
        forcing_sppt=4*points,
    )
    if skeb:
        arrays.update(forcing_sink=4*levels*edges,
                      forcing_dissipation=4*levels,
                      forcing_streamfunction=4*vertices,
                      forcing_curl=4*edges,
                      forcing_norm=4,
                      forcing_temperature=4*cells)
        if two_ramps:
            arrays.update(member_heat_taper=4*levels*cells)
    return arrays

#: The vertical level count every measurement in this module was taken at.
#: The tiled-workspace terms are functions of it; the per-cell slope and the
#: cores are NOT re-derivable at another ``nz`` from anything measured here.
MODEL_VERTICAL_LEVELS = 55

#: The native x4.163842 cell count the frozen proof runs at.  Restated here
#: (rather than imported from the registry) because this module must import
#: with no numpy on the box; the registry test asserts the two agree.
NATIVE_MESH_CELLS = 163_842


# ---------------------------------------------------------------------------
# the card
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CardProfile:
    """The card properties every card-scaled term in the model reads.

    Two numbers, both published by the CUDA driver and both read at decision
    time by the door: the multiprocessor count and the maximum resident
    threads per multiprocessor.  Nothing here is a nameplate memory size --
    the door measures free memory separately and never carries it between
    decisions.
    """

    name: str
    multiprocessors: int
    max_threads_per_sm: int = 1536

    @property
    def resident_threads(self) -> int:
        """Threads the card can hold resident: what CUDA prices a per-thread
        local frame at, and what the radiation chunk width is derived from."""

        return int(self.multiprocessors) * int(self.max_threads_per_sm)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "multiprocessors": int(self.multiprocessors),
            "max_threads_per_sm": int(self.max_threads_per_sm),
            "resident_threads": self.resident_threads,
        }


def card_profile_from_attributes(
    name: str, attributes: Mapping[str, Any]
) -> CardProfile:
    """A :class:`CardProfile` from a CuPy ``Device.attributes`` mapping.

    The door calls this with what the driver reports right now.  A card this
    project has never seen gets a real profile rather than a default, which
    is the whole point of the borrowed-row defect's fix.
    """

    sms = attributes.get("MultiProcessorCount")
    threads = attributes.get("MaxThreadsPerMultiProcessor")
    if not sms or int(sms) <= 0:
        raise ValueError(
            "MultiProcessorCount missing or non-positive; the device-memory "
            "model prices the CUDA local-memory backing store and the "
            "radiation chunk width from it, so a card with no SM count "
            "cannot be given a footprint row"
        )
    if not threads or int(threads) <= 0:
        threads = 1536
    return CardProfile(
        name=str(name), multiprocessors=int(sms), max_threads_per_sm=int(threads)
    )


#: The cards this project has run on.  A row here is a convenience for
#: reports and tests; the door never looks a card up by name, it reads the
#: driver.
KNOWN_CARDS: Mapping[str, CardProfile] = MappingProxyType(
    {
        "32gib-170sm": CardProfile("RTX 5090 (32,607 MiB, sm_120)", 170, 1536),
        "24gib-128sm": CardProfile("RTX 4090 (24,564 MiB, sm_89)", 128, 1536),
        "16gib-70sm": CardProfile("RTX 5070 Ti (16,303 MiB, sm_120)", 70, 1536),
        "10gib-68sm": CardProfile("RTX 3080 (10,240 MiB, sm_86, WDDM)", 68, 1536),
        "96gib-188sm": CardProfile(
            "RTX PRO 6000 Blackwell Server (97,887 MiB, sm_120)", 188, 1536
        ),
        "h100-80gb": CardProfile("NVIDIA H100 80GB HBM3 (81,559 MiB, sm_90)", 132, 2048),
        "b200": CardProfile("NVIDIA B200 (183,359 MiB, sm_100)", 148, 2048),
    }
)

#: The card every measured row of record was taken on, and the card a
#: derived row is derived FROM.
REFERENCE_CARD = KNOWN_CARDS["32gib-170sm"]


@dataclass(frozen=True)
class CardCountRow:
    """Scheduling policy, separate from the measured memory admission sum."""

    key: str
    min_cells: int
    max_cells: int
    min_card_bytes: int
    max_card_bytes: int
    counts: tuple[int, ...]


# Descending counts use the visible rental allocation. A small mesh keeps
# the existing single-card loop. Exact local halo sizes still pass the
# shaped footprint admission before any device stack is constructed.
EVERY_COUNT = (8, 7, 6, 5, 4, 3, 2, 1)
CARD_COUNT_ROWS = (
    CardCountRow("small-mesh", 1, 65_535, 0, 2**63 - 1, (1,)),
    CardCountRow("medium-small-memory", 65_536, 131_071, 0, 24 * 1024**3 - 1, EVERY_COUNT),
    CardCountRow("medium-capacity-memory", 65_536, 131_071, 24 * 1024**3, 2**63 - 1, EVERY_COUNT),
    CardCountRow("large-small-memory", 131_072, 2**63 - 1, 0, 24 * 1024**3 - 1, EVERY_COUNT),
    CardCountRow("large-medium-memory", 131_072, 2**63 - 1, 24 * 1024**3, 48 * 1024**3 - 1, EVERY_COUNT),
    CardCountRow("large-capacity-memory", 131_072, 2**63 - 1, 48 * 1024**3, 2**63 - 1, EVERY_COUNT),
)


def select_card_count(cells: int, card_memory_bytes: int, visible_cards: int, *, levels: int = 55, fits=None,
                      several: tuple[bool, str] = (True, "")) -> dict[str, Any]:
    """Choose a table count without CUDA or a case-specific branch: the count the measured splits pay for, more where
    only that holds the run (:func:`woof.hex.card_choice.choose`; ``fits``, ``levels`` and ``several`` are its own).
    With no ``fits`` a card under 24 GiB takes every card the row allows, as nothing here says fewer hold the run."""
    if cells < 1 or card_memory_bytes < 0 or visible_cards < 1:
        raise ValueError(
            f"cannot schedule {cells} cells on {visible_cards} visible cards "
            f"with {card_memory_bytes} memory bytes; a nonempty mesh and card allocation are required"
        )
    rows = [row for row in CARD_COUNT_ROWS
            if row.min_cells <= cells <= row.max_cells
            and row.min_card_bytes <= card_memory_bytes <= row.max_card_bytes]
    if len(rows) != 1:
        raise ValueError(f"card-count table has {len(rows)} rows for {cells} cells and {card_memory_bytes} card bytes")
    row = rows[0]
    if fits is None and row.max_card_bytes < 24 * 1024**3:
        choice = {"selected_cards": next(count for count in row.counts if count <= visible_cards), "reason": "memory"}
    else:
        from .card_choice import choose
        choice = choose(cells, visible_cards, levels=levels, fits=fits, several=several, counts=row.counts)
    count = choice["selected_cards"]
    return {**choice, "row": row.key, "cells": int(cells), "card_memory_bytes": int(card_memory_bytes),
            "visible_cards": int(visible_cards), "selected_cards": count,
            "basis": "scheduling row; exact local footprint admission follows"}


def single_card_rows(cells: int) -> bool:
    """Whether every memory tier for this mesh selects the existing loop."""
    rows = [row for row in CARD_COUNT_ROWS if row.min_cells <= cells <= row.max_cells]
    return bool(rows) and all(row.counts == (1,) for row in rows)


# ---------------------------------------------------------------------------
# the tiled workspaces -- the term the affine row did not have
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TiledWorkspace:
    """A physics workspace sized to ``min(cells, tile)`` where the tile is a
    property of the CARD.

    Grell-Freitas and YSU both moved their column arrays out of the CUDA
    per-thread local frame and into a global workspace sized to the threads
    in flight (the local-frame cut).  A local frame is priced by CUDA at the
    card's WHOLE resident-thread capacity; a workspace is priced at the tile.
    That is why these terms exist at all, and why they are card-scaled.

    ``slots`` and ``block`` are the engine's own constants, restated here
    because this module imports with no engine on the box.
    ``tests/test_device_admission.py`` asserts they still agree with
    ``woof.core`` whenever the engine checkout is importable.
    """

    name: str
    slots: int
    block: int
    blocks_per_sm: int
    level_offset: int
    level_floor: int
    dtype_bytes: int
    site: str
    provenance: str

    def tile_columns(self, cells: int, card: CardProfile) -> int:
        """Columns kept in flight: the card's capacity, capped by the mesh."""

        tile = int(self.blocks_per_sm) * int(self.block) * int(card.multiprocessors)
        return max(int(self.block), min(int(cells), tile))

    def bytes_for(
        self, cells: int, card: CardProfile, levels: int = MODEL_VERTICAL_LEVELS
    ) -> int:
        """The workspace this card allocates for this mesh, in bytes.

        Rounded up to whole blocks, because both kernels interleave the
        workspace by lane within a block: the unit of allocation is one
        block's region, not one column's.
        """

        columns = self.tile_columns(cells, card)
        blocks = -(-columns // int(self.block))
        extent = max(int(self.level_floor), int(levels)) + int(self.level_offset)
        return blocks * int(self.slots) * extent * int(self.block) * int(self.dtype_bytes)

    def knee_cells(self, card: CardProfile) -> int:
        """The cell count above which this term stops growing."""

        return int(self.blocks_per_sm) * int(self.block) * int(card.multiprocessors)


#: Grell-Freitas.  ``GFWS_SLOT_COUNT_COL + GFWS_SLOT_COUNT_DRV = 90 + 36``,
#: ``GF_BLOCK = 64``, ``GF_TILE_BLOCKS_PER_SM = 4``, extent
#: ``gf_kernel_capacity(nz) + 9`` with ``gf_kernel_capacity`` floored at the
#: compiled ``_GF_KMAX_DEFAULT = 40``.  Reproduces the ledger's measured
#: 1,262.0 MiB (x1, 641 blocks) and 1,338.8 MiB (x4, 680 blocks) exactly.
GRELL_FREITAS_WORKSPACE = TiledWorkspace(
    name="grell_freitas_column_workspace",
    slots=90 + 36,
    block=64,
    blocks_per_sm=4,
    level_offset=9,
    level_floor=40,
    dtype_bytes=4,
    site="woof/core/gf.py::gf_workspace_floats via gf_tile_columns",
    provenance=(
        "engine constants GFWS_SLOT_COUNT_COL=90, GFWS_SLOT_COUNT_DRV=36, "
        "GF_BLOCK=64, GF_TILE_BLOCKS_PER_SM=4, _GF_KMAX_DEFAULT=40.  "
        "Verified against the merged-tip per-allocation ledger: 1,262.0 MiB at 40,962 "
        "cells and 1,338.8 MiB at 163,842 on the 170 SM card, ratio 1.06, "
        "which is 680/641 blocks and not 4.00"
    ),
)

#: YSU.  ``YSUWS_SLOTS = 18``, ``YSU_BLOCK = 32``,
#: ``YSU_TILE_BLOCKS_PER_SM = 16``, extent ``nz + 1``.  Reproduces the
#: ledger's 157.6 MiB (x1, 1,281 blocks) and 334.7 MiB (x4, 2,720 blocks).
YSU_WORKSPACE = TiledWorkspace(
    name="ysu_column_workspace",
    slots=18,
    block=32,
    blocks_per_sm=16,
    level_offset=1,
    level_floor=0,
    dtype_bytes=4,
    site="woof/core/physics_inventory.py::ysu_workspace_floats via ysu_tile_columns",
    provenance=(
        "engine constants YSUWS_SLOTS=18, YSU_BLOCK=32, "
        "YSU_TILE_BLOCKS_PER_SM=16.  Verified against the per-allocation ledger merged-tip "
        "ledger: 157.6 MiB at 40,962 cells and 334.7 MiB at 163,842 on the "
        "170 SM card, ratio 2.12, which is 2,720/1,281 blocks and not 4.00"
    ),
)

#: The workspaces the model charges, in order.
TILED_WORKSPACES: tuple[TiledWorkspace, ...] = (
    GRELL_FREITAS_WORKSPACE,
    YSU_WORKSPACE,
)


# ---------------------------------------------------------------------------
# the radiation chunk -- the card-scaled step function
# ---------------------------------------------------------------------------
#: ``woof.core.rrtmg_lw.BATCH_CHUNK_QUANTUM``.
RADIATION_CHUNK_QUANTUM = 256
#: ``woof.core.rrtmg_sw.SW_BATCH_COLUMN_CHUNK_CEILING`` and ``NGPTSW``.
SHORTWAVE_CHUNK_CEILING = 2048
SHORTWAVE_GPOINTS = 112
#: ``SPCVMC_WK_ARRAYS`` -- the float32 arrays the spcvmc workspace holds per
#: thread, one thread per (column, g-point) pair.
SPCVMC_WK_ARRAYS = 35


def radiation_chunk_columns(
    card: CardProfile,
    threads_per_column: int = SHORTWAVE_GPOINTS,
    ceiling: int = SHORTWAVE_CHUNK_CEILING,
    quantum: int = RADIATION_CHUNK_QUANTUM,
) -> int:
    """Columns per radiation chunk on this card -- ``batch_column_chunk``.

    The engine's own narrowing (the device-sized radiation chunk): the smallest multiple of ``quantum``
    whose launch covers the card's resident threads, clamped to the ceiling.
    Restated here rather than imported because this module must price a
    footprint on a box with no CUDA lane; the test asserts the two agree.

    Measured consequence, which is why it is in the model: on the 70 SM part
    the shortwave chunk halves from 2,048 to 1,024 columns and the step-6
    pool event shrinks from +1,745.7 MiB to +872.8 MiB.
    """

    resident = int(card.resident_threads)
    if resident <= 0:
        return int(ceiling)
    need = -(-resident // int(threads_per_column))
    need = -(-need // int(quantum)) * int(quantum)
    return max(int(quantum), min(int(ceiling), need))


def shortwave_workspace_bytes(
    card: CardProfile, levels: int = MODEL_VERTICAL_LEVELS
) -> int:
    """The RRTMG shortwave ``spcvmc`` workspace: ONE contiguous block.

    ``cp.zeros((nc * NGPTSW, SPCVMC_WK_ARRAYS * nl1), float32)`` at
    ``woof/core/rrtmg_sw.py``, where ``nc`` is the chunk width and
    ``nl1 = nlayers + 1 = levels + 2``.  At 2,048 columns and 55 levels that
    is exactly 1,830,420,480 B = 1,745.6 MiB, which is the block the per-allocation ledger
    ledger records as the largest single allocation live at the 40,962-cell
    global peak -- **identical at 163,842 cells**.

    This is the margin's first named component: it is the largest thing in
    the footprint that does not scale with the mesh, so it is the thing whose
    arena placement can move the pool high-water without any input changing.
    """

    columns = radiation_chunk_columns(card)
    return columns * SHORTWAVE_GPOINTS * SPCVMC_WK_ARRAYS * (int(levels) + 2) * 4


#: The margin's second named component: the gap between the per-process
#: ``nvidia-smi`` convention the rows are fitted on and the whole-device
#: convention a door faces.  MEASURED both ways in one process, twice:
#: 11.2 MiB on the x4 arm and 0.75 MiB on the graded arm.  The larger is
#: carried.
CONVENTION_MARGIN_BYTES = int(round(11.2 * MIB))

#: What a row measured before the merged tip must be restated by.  The
#: 2026-08-26 re-fit measured the same mesh on the same card at the merged
#: tip and at hex ``7fe514b``: ``x1.40962`` rose 484.0 MiB.  A row taken at
#: an older tip is an under-statement by about that, and a gate must not
#: quote an under-statement without saying so.
PIN_RESTATEMENT_BYTES = int(round(484.0 * MIB))

#: What a global row measured on the 2026-08 proof stack must be restated
#: by, per cell, to price the stack the door runs today.  THE BREAKAGE IT
#: PREVENTS (measured 2026-10-11, RTX PRO 6000 host, RTX PRO 6000, 188 SM, hex
#: development branch + engine 9f3f52565): a bare-defaults 30 km
#: global run (655,362 cells) peaked 82,404 MiB on its process after the
#: door priced it at 66,086 MiB from the 170 SM row; the door admitted it
#: and, before the late-health fix, it ran out of card memory.  The proof
#: rows were fitted on the x4 recorded schedule, which runs the monotonic
#: scalar limiter OFF, before CUDA-graph subcycle staging and before New
#: Tiedtke became the 30 km default; the bare MPAS-A defaults run all
#: three.  The per-allocation hook at the peak put the limiter's work
#: arrays alone at 11,580 MiB live (two species x level x edge, two
#: species x interface x cell and six species x level x cell arrays, in the
#: run that ran out of memory) and the graph's staged inputs
#: at 7,018 MiB, all mesh-scaled.  The restatement is the measured 188 SM
#: slope (:data:`_SHAPED_ROWS` ``global/188sm``) less the 170 SM proof
#: slope; it is a property of the build, as the slope is, and is carried
#: by every global row measured on the older stack and by every derived
#: row.  Not measured on those cards: a ledger arm on each replaces it.
STACK_RESTATEMENT_BYTES_PER_CELL = 124_655.2996 - 96_581.5833

#: What arming the forecast rollback (``--stop-on-refusal``) adds, per cell.
#: The plain forecast loop then keeps two committed boundaries for the late
#: health gate and a per-step physics boundary export.  MEASURED
#: 2026-10-11 on the 30 km global run above: the two-deep snapshot's own
#: receipt reports 24,070,131,576 device bytes, and the per-allocation hook
#: puts one seam export at 7,462.6 MiB (half of the two slots' 14,925.2
#: MiB; the per-step physics export copies the same arrays).  31.9 GB over
#: 655,362 cells.  THE BREAKAGE IT PREVENTS: an armed run admitted at the
#: bare-run price dies part-way into its first steps, as the 30 km run did
#: at 97 GB while it carried the two-deep snapshot unread.
ROLLBACK_ARMED_BYTES_PER_CELL = (24_070_131_576 + 7_462.6 * MIB) / 655_362

#: The CUDA per-thread local frame the widest LAUNCHED kernel carries, from
#: the ledger's ``local_memory_model.max_local_size_bytes`` at the merged tip
#: (``wsm6_column``, 7,216 B).  CUDA reserves one per-context backing store
#: of this times the card's resident threads, at first launch, and never
#: returns it -- so it is the largest card-scaled term in the core and the
#: one a derived row rescales.  The reservation CUDA actually takes is for
#: achievable occupancy and is therefore <= this product, which makes a
#: derived row conservative.
WIDEST_LAUNCHED_LOCAL_FRAME_BYTES = 7_216


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StagePeakFit:
    """A device high-water fit, including retained pool and outside-pool bytes.

    The intercept belongs to this measured stage trend, not to the physical
    core. Taking its maximum with the existing shaped row preserves the
    smaller-mesh floor where a large-mesh trend extrapolates below it.
    """

    stage: str
    cells: tuple[int, int]
    peak_bytes: tuple[int, int]

    @property
    def bytes_per_cell(self) -> float:
        return max(0.0, (self.peak_bytes[1] - self.peak_bytes[0])
                   / (self.cells[1] - self.cells[0]))

    @property
    def intercept_bytes(self) -> float:
        return max(peak - self.bytes_per_cell * cells
                   for cells, peak in zip(self.cells, self.peak_bytes))

    def predict_bytes(self, cells: int) -> float:
        return self.intercept_bytes + self.bytes_per_cell * cells

    def as_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "measured_cells": list(self.cells),
                "measured_peak_bytes": list(self.peak_bytes),
                "intercept_bytes": self.intercept_bytes,
                "bytes_per_cell": self.bytes_per_cell,
                "scope": "two measured sizes; extrapolated outside their interval"}


@dataclass(frozen=True)
class ShapedFootprintModel:
    """One card's, one configuration's footprint row -- core plus shape.

    ``predict_bytes`` and ``max_cells`` keep the signatures the affine
    :class:`FootprintModel` had, so every caller of the admission sum is
    unchanged; what moved is what those methods compute.
    """

    core_bytes: float
    bytes_per_cell: float
    card: CardProfile
    configuration: str
    provenance: str
    levels: int = MODEL_VERTICAL_LEVELS
    measured: bool = True
    derived_from: str | None = None
    #: :data:`STACK_RESTATEMENT_BYTES_PER_CELL` on a row measured on the
    #: 2026-08 proof stack; zero on a row measured on today's.
    restated_bytes_per_cell: float = 0.0
    #: :data:`ROLLBACK_ARMED_BYTES_PER_CELL` when the run arms the forecast
    #: rollback (``--stop-on-refusal``); zero otherwise.
    rollback_bytes_per_cell: float = 0.0
    stage_peak_fits: tuple[StagePeakFit, ...] = ()
    radiation_chunk_override: int | None = None
    shortwave_arrays_override: int | None = None

    # -- the terms, each nameable on its own ------------------------------
    @property
    def effective_bytes_per_cell(self) -> float:
        """Every per-cell term this row charges, summed."""

        return (
            float(self.bytes_per_cell)
            + float(self.restated_bytes_per_cell)
            + float(self.rollback_bytes_per_cell)
        )

    def tiled_bytes(self, cells: int) -> int:
        return sum(
            ws.bytes_for(int(cells), self.card, self.levels)
            for ws in TILED_WORKSPACES
        )

    def tiled_breakdown(self, cells: int) -> dict[str, int]:
        return {
            ws.name: ws.bytes_for(int(cells), self.card, self.levels)
            for ws in TILED_WORKSPACES
        }

    def predict_bytes(self, cells: int) -> float:
        if cells <= 0:
            raise ValueError("cells must be positive")
        shaped = (
            float(self.core_bytes)
            + (self.effective_bytes_per_cell - self.rollback_bytes_per_cell) * int(cells)
            + float(self.tiled_bytes(int(cells)))
        )
        peak = max((fit.predict_bytes(int(cells)) for fit in self.stage_peak_fits), default=shaped)
        return max(shaped, peak) + self.rollback_bytes_per_cell * int(cells)

    # -- the margin, and what each part of it absorbs ----------------------
    def margin_terms(self) -> dict[str, dict[str, Any]]:
        """The margin, itemised.  Every entry names its breakage."""

        columns = self.radiation_chunk_override or radiation_chunk_columns(self.card)
        arrays = self.shortwave_arrays_override or SPCVMC_WK_ARRAYS
        workspace = columns * SHORTWAVE_GPOINTS * arrays * (int(self.levels) + 2) * 4
        return {
            "arena_placement": {
                "bytes": workspace,
                "columns": columns,
                "workspace_arrays": arrays,
                "absorbs": (
                    "the RRTMG shortwave spcvmc workspace being mapped "
                    "fresh instead of served from the CuPy pool's free list "
                    "at the instant radiation runs"
                ),
                "breakage": (
                    "the run dies inside a CuPy allocation part-way through "
                    "the first radiation call, minutes in, on a card the gate "
                    "had already admitted"
                ),
                "measured": ((
                    "24 km census: 8,192 columns x 112 g-points x 16 arrays x "
                    "57 levels x 4 bytes = 3,192 MiB, observed as one pool "
                    "request; 22 km auto width is 7,936 columns. Holds the "
                    "larger observed block for arena placement, a derived "
                    "margin rather than another measured device peak"
                ) if self.radiation_chunk_override is not None else (
                    "freeing 38.4 MiB EARLIER in the run moved x1.40962's pool "
                    "high-water 5,404.5 -> 7,111.7 MiB, +1,707.2 MiB, "
                    "reproduced across two runs one of which was on an idle "
                    "card (STATE.md, the construction-diagnostic hold)"
                )),
                "scales_with": "the card's radiation chunk width",
            },
            "instrument_convention": {
                "bytes": CONVENTION_MARGIN_BYTES,
                "absorbs": (
                    "the gap between the per-process nvidia-smi rows these "
                    "cores are fitted on and the whole-device free memory a "
                    "door reads"
                ),
                "breakage": (
                    "a card with exactly the predicted peak free is short by "
                    "the convention gap and refuses or dies at the margin"
                ),
                "measured": (
                    "11.2 MiB on the x4 arm and 0.75 MiB on the graded arm, "
                    "both conventions sampled in one process"
                ),
                "scales_with": "nothing",
            },
        }

    def margin_bytes(self) -> int:
        return int(sum(term["bytes"] for term in self.margin_terms().values()))

    # -- the sums the gates use -------------------------------------------
    def required_bytes(self, cells: int, margin_bytes: int | None = None) -> int:
        margin = self.margin_bytes() if margin_bytes is None else int(margin_bytes)
        return int(round(self.predict_bytes(int(cells)))) + margin

    def max_cells(self, budget_bytes: int, margin_bytes: int | None = None) -> int:
        """Largest cell count this budget admits.

        Solved by bisection rather than by division because the model is
        piecewise linear: the tiled terms stop growing at their knees, so
        there is no single slope to divide by.
        """

        margin = self.margin_bytes() if margin_bytes is None else int(margin_bytes)
        budget = int(budget_bytes) - margin
        if budget <= 0 or self.effective_bytes_per_cell <= 0.0:
            return 0
        if self.predict_bytes(1) > budget:
            return 0
        low, high = 1, 1
        while self.predict_bytes(high) <= budget:
            low = high
            high *= 2
            if high > 1 << 40:  # pragma: no cover - no mesh is this large
                return low
        while low + 1 < high:
            mid = (low + high) // 2
            if self.predict_bytes(mid) <= budget:
                low = mid
            else:
                high = mid
        return low

    def as_dict(self) -> dict[str, Any]:
        return {
            "shape": ("max(shaped footprint, measured stage peaks) + rollback staging"
                      if self.stage_peak_fits else
                      "core + sum(tiled workspaces at min(cells, tile)) + slope * cells"),
            "core_bytes": float(self.core_bytes),
            "core_mib": float(self.core_bytes) / MIB,
            "bytes_per_cell": float(self.bytes_per_cell),
            "restated_bytes_per_cell": float(self.restated_bytes_per_cell),
            "rollback_bytes_per_cell": float(self.rollback_bytes_per_cell),
            "effective_bytes_per_cell": self.effective_bytes_per_cell,
            "configuration": self.configuration,
            "levels": int(self.levels),
            "card": self.card.as_dict(),
            "measured": bool(self.measured),
            "derived_from": self.derived_from,
            "tiled_workspace_knee_cells": {
                ws.name: ws.knee_cells(self.card) for ws in TILED_WORKSPACES
            },
            "stage_peak_fits": [fit.as_dict() for fit in self.stage_peak_fits],
            "radiation_chunk_columns": self.radiation_chunk_override or radiation_chunk_columns(self.card),
            "margin_bytes": self.margin_bytes(),
            "margin_terms": self.margin_terms(),
            "provenance": self.provenance,
            # Kept so a receipt written against the affine row still finds a
            # field with this name; it is the core, and it is NOT the retired
            # row's fixed term.
            "fixed_bytes": float(self.core_bytes),
            "fixed_mib": float(self.core_bytes) / MIB,
        }


# ---------------------------------------------------------------------------
# the measured rows
# ---------------------------------------------------------------------------
def row_key(configuration: str, card: CardProfile) -> str:
    return f"{configuration}/{int(card.multiprocessors)}sm"


#: The measured rows.  Keyed by configuration and multiprocessor count,
#: because those are the two things that actually move the core: what device
#: stack is built, and how many threads the card holds resident.
_SHAPED_ROWS: dict[str, dict[str, Any]] = {
    "global/170sm": {
        "core_bytes": 3_860_338_719.0,
        "bytes_per_cell": 96_581.5833,
        "card": "32gib-170sm",
        "configuration": "global",
        "measured": True,
        "stack": "proof-2026-08",
        "provenance": (
            "two-point fit on the per-allocation ledger session measured "
            "2026-08-26 on an RTX 5090 (170 SM) at the merged tip, "
            "hex 2009db7 + engine 26daaab7e: x1.40962 peaked 8,874.0 MiB and "
            "x4.163842 20,446.0 MiB, both by this process's nvidia-smi row.  "
            "The tiled-workspace terms are subtracted from both points BEFORE "
            "the fit, which is the whole difference from the retired affine "
            "row: 2,167 B/cell of that row's slope was GF and YSU tile growth "
            "between a mesh below both knees and a mesh above both.  "
            "evidence/memory-row-refit-20260826/"
        ),
    },
    "global/70sm": {
        "core_bytes": 1_084.9401 * MIB + PIN_RESTATEMENT_BYTES,
        "bytes_per_cell": 115_143.1,
        "card": "16gib-70sm",
        "configuration": "global",
        "measured": True,
        "stack": "proof-2026-08",
        "provenance": (
            "two-point fit on the per-allocation ledger session measured 2026-08-25 on "
            "an RTX 5070 Ti (70 SM) at hex 5252421 + engine "
            "26daaab7e: x1.40962 peaked 6,272.0 MiB and u96.64002 8,802.0 MiB.  "
            "NOT MEASURED AT THE MERGED TIP -- the core carries "
            "PIN_RESTATEMENT_BYTES (+484.0 MiB, what the tip moved x1 by on "
            "the 170 SM card) so the row is not quoted as an under-statement.  "
            "CAVEAT CARRIED FROM THE 08-24 FIT ON THIS CARD: the two peaks "
            "land at different instants and the pair separates core from slope "
            "imperfectly, which is why this row's slope is 19 % above the 170 "
            "SM card's over a lever arm one fifth as long.  One per-allocation ledger arm at "
            "the tip on a third mesh replaces it.  "
            "evidence/l6-capacity-20260825/ (the 70 SM card's run)"
        ),
    },
    "global/68sm": {
        "core_bytes": 755.7227 * MIB + PIN_RESTATEMENT_BYTES,
        "bytes_per_cell": 96_581.5833,
        "card": "10gib-68sm",
        "configuration": "global",
        "measured": True,
        "stack": "proof-2026-08",
        "provenance": (
            "single-point core from the per-allocation ledger row measured 2026-08-25 on "
            "an RTX 3080 driving a Windows desktop (68 SM, sm_86, WDDM) at hex 5252421 + engine "
            "26daaab7e: x1.40962 peaked 6,340.5 MiB device-view.  WDDM "
            "publishes no per-process row, so that figure INCLUDES the "
            "desktop's 1,142.5 MiB run-start baseline and the baseline is "
            "REMOVED here -- the door compares against free memory, which "
            "already has the desktop taken out of it, so a core carrying the "
            "baseline charges the desktop twice.  The retired tier row "
            "(2,483.0 MiB fixed) did exactly that.  Slope BORROWED from the "
            "170 SM row because the slope is a property of the build; core "
            "carries PIN_RESTATEMENT_BYTES.  "
            "evidence/l6-capacity-20260825/desktop3080/"
        ),
    },
    "limited-area/170sm": {
        "core_bytes": 6_324.7 * MIB,
        "bytes_per_cell": 96_581.5833,
        "card": "32gib-170sm",
        "configuration": "limited-area",
        "measured": True,
        # The pinned regional record runs the limiter off and its five
        # culls were measured whole-run at the door; nothing measured
        # restates it.
        "stack": "regional-2026-08",
        "provenance": (
            "ENVELOPE, NOT A FIT.  The per-allocation instrument has never "
            "been run on a regional mesh, so this core is the LARGEST residue "
            "(peak minus tiled terms minus slope*cells) over the five "
            "concentric culls measured 2026-08-27 on an RTX 5090, "
            "all 1,080 steps of full physics at dt 20 s through "
            "`woof hex forecast --lbc-dir`, whole-device sampler on an idle "
            "card: r4.75.4440 5,552 MiB, r4.75.7975 7,336, r4.75.11020 7,670, "
            "r4.75.14050 7,712, r4.75.15755 7,728.  The five residues span "
            "4,988-6,325 MiB and the largest is taken, so this row "
            "over-predicts the other four by up to 1,337 MiB.  The regional "
            "device stack is a different configuration -- padded atmosphere, "
            "two levels of lateral-boundary state, 22 more kernels -- and it "
            "is 85 % mesh-independent at these cell counts, which is why the "
            "retired affine row over-predicted every cull by 1.2-1.9 GiB.  "
            "Slope BORROWED from the global 170 SM row: four of the five "
            "points are flat to within 228 MiB across a 1.98x cell count, so "
            "these five cannot determine a slope.  ONE per-allocation ledger arm on a "
            "cull replaces this whole row.  evidence/nest-ratio-20260827/"
        ),
    },
    "global/188sm": {
        "core_bytes": 2_771_989_299.0,
        "bytes_per_cell": 124_655.2996,
        "card": "96gib-188sm",
        "configuration": "global",
        "measured": True,
        "stack": "bare-defaults-2026-10",
        "provenance": (
            "single-mesh row, split by the per-allocation hook, measured "
            "2026-10-11 on an RTX PRO 6000 Blackwell Server (188 SM, "
            "97,887 MiB) at hex development branch + the "
            "late-health fix, engine 9f3f52565, through the bare forecast "
            "door: x1.655362 (655,362 cells, 55 levels), GFS 2026-10-03 "
            "12Z, MPAS-A defaults (monotonic limiter, CUDA-graph "
            "subcycles, New Tiedtke at 30 km).  The 6 h run (120 steps) "
            "peaked 82,963 MiB on the card, 82,404 MiB above the card's "
            "559 MiB idle floor; the 1 h run peaked 81,311.  CORE: at the "
            "1 h run's device peak the hook found 2,127.2 MiB of live "
            "blocks that are not a whole multiple of the cell, edge or "
            "vertex count and 2,367 MiB of device memory outside the CuPy "
            "pool (context, module images, local-memory backing store); "
            "their sum less this card's tiled workspaces (1,850.6 MiB) is "
            "the core.  SLOPE: the rest of the 6 h peak over the cell "
            "count, which therefore carries the pool's cached blocks.  ONE "
            "mesh: core and slope are separated by the ledger, not by a "
            "second mesh; a second-mesh arm replaces the split"
        ),
    },
}

SHAPED_ROWS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {key: MappingProxyType(dict(row)) for key, row in _SHAPED_ROWS.items()}
)

#: The global row the door prices TODAY's build with.  The four global rows
#: above are measurements of earlier builds and stay as the record they are
#: (their receipts, the restatement and the tests that refit them); none of
#: them is the door's price for the global configuration any more.
#:
#: THE BREAKAGE IT PREVENTS.  The hex memory census cuts (branch
#: hex/mem-census-cuts, 2026-10-16: census items 3, 4, 5, 7, 9 and 11 with
#: the mesh, state-levels, acoustic, diagnostics, pool and io-halo memory
#: lanes) cut route A's device peak to under half at 60 km.  Priced with the
#: earlier rows the door refused every run the cuts made fit -- x1.163842 on
#: an RTX 5090 with 18.4 GB free was refused at 24,832.6 MiB predicted while
#: it peaks at 12,244 MiB -- and at the same time UNDER-priced the build it
#: was fitted for: that build measured 27,882 MiB at x1.163842 against the
#: 24,832.6 MiB the 170 SM row predicted, so a card with 26.6 GB free was
#: admitted into an out-of-memory.
#:
#: MEASURED 2026-10-16 on an RTX 5090 (170 SM), route A
#: (default ArWen physics) through the bare forecast door, one hour each, the
#: run's own nvidia-smi row sampled every 500 ms, the same inputs and card for
#: both arms:
#:
#:   ==========  ===============================  =================================
#:   mesh        before: hex 3b6175b3 + engine    after: hex/mem-census-cuts e212d4a5
#:               088511604c6 (graphs on)          + engine cb2a7f4af54 (eager)
#:   ==========  ===============================  =================================
#:   x1.40962    9,892 MiB (6 steps)              5,726 MiB
#:   x1.163842   27,882 MiB (10 steps)            12,244 MiB
#:   ==========  ===============================  =================================
#:
#: Every history word of every frame identical between the arms (46
#: variables x 3 frames; 140,211,882 and 560,830,122 words).  The row is the
#: two-point fit of the "after" arm the way every row here is fitted: the
#: tiled workspaces (1,419.6 and 1,673.4 MiB) come off both points first.
#: The core carries the card-sized radiation chunk and the CUDA local-memory
#: store, so another card is DERIVED from this row by model_for_card's two
#: card-scaled mechanisms, exactly as before.
CURRENT_GLOBAL_ROW: Mapping[str, Any] = MappingProxyType({
    "core_bytes": 2_326_008_761.0,
    "bytes_per_cell": 53_454.1167,
    "card": "32gib-170sm",
    "configuration": "global",
    "measured": True,
    "stack": "census-cuts-2026-10",
    "provenance": (
        "two-point fit, hex/mem-census-cuts e212d4a5 + engine "
        "development branch cb2a7f4af54, RTX 5090 (170 SM), route A, bare "
        "forecast door, 1 h: x1.40962 peaked 5,726 MiB and x1.163842 12,244 "
        "MiB by this process's nvidia-smi row; the same runs on hex 3b6175b3 + "
        "engine 088511604c6 peaked 9,892 and 27,882 MiB with every history "
        "word identical.  Tiled workspaces subtracted before the fit.  "
        "Measured 2026-10-16."
    ),
})

#: What one same-host rank costs per LOCAL column on today's build (its own
#: cells plus its K=3 halo), measured with two ranks on one RTX 5090
#: (``--samehost-devices 0,0``), route A, 1 h, hex/mem-census-cuts e212d4a5:
#: x1.40962 (21,553 + 21,557 local cells) peaked 6,054 MiB and x1.163842
#: (83,946 + 83,940) 14,818 MiB, one process holding both ranks.  The fit
#: (tiled workspaces per rank first) is 58,267.3 B per local cell and 1,082.8
#: MiB per rank; a rank on its own card is charged that card's whole single-card
#: core instead, which is larger.  The same 120 km pair on hex 3b6175b3 peaked
#: 12,904 MiB, history words identical.
#:
#: THE BREAKAGE IT RETIRES, AND THE ONE IT STILL PREVENTS.  The 2026-10-12
#: envelope (:data:`SAMEHOST_RANK_ENVELOPE_PEAK_BYTES`, 65,123 MiB at 334,756
#: local columns) priced the same-host overhead the single-card census could
#: not see: about 57.6 KB per column of construction-stream blocks stranded in
#: an arena the stepping stream never reused and halo fields held to the end
#: of the step.  The io-halo memory lane fixed both (merged in
#: hex/mem-census-cuts), so the envelope stops being the price; a rank is still
#: never priced below this measured same-host slope, which is what keeps the
#: four-card 15 km run that died at step 43 refused on a build that still
#: carries the overhead (that build no longer prices from this row).
SAMEHOST_RANK_BYTES_PER_CELL = 58_267.3


#: The largest per-card peak measured for ONE same-host rank on a 188 SM
#: card, and the local column count it carried: 15 km x1.2621442 on 8 x RTX
#: PRO 6000, 334,756 local columns per rank, 65,123 MiB (nvidia-smi, the
#: largest of the 8 cards; hex 15km-speed branch d04c30d + native ozone
#: bridge, the wide radiation chunk this tree runs).  The same rank size on
#: two cards (30 km, 327,681 columns) peaked 57,533-61,345 MiB in four arms.
#: Receipts: the 15 km speed sprint report of 2026-10-11
#: ("Before and after") and evidence/g1/g1-30km-2card-table.md.
SAMEHOST_RANK_ENVELOPE_PEAK_BYTES = 65_123 * MIB
SAMEHOST_RANK_ENVELOPE_LOCAL_CELLS = 334_756


@dataclass(frozen=True)
class SameHostRankPeak:
    """One same-host rank's whole-run per-card peak, measured on a card of this SM count."""

    multiprocessors: int
    levels: int
    local_cells: int
    peak_mib: float
    receipt: str
    #: 1 for the single-card loop, otherwise the same-host rank count measured.
    ranks: int = 2


#: Whole-run per-card peaks of ONE same-host rank on its own card, measured.
#:
#: THE BREAKAGE IT PREVENTS (2026-10-24, 2 x RTX PRO 6000): the 30 km
#: globe on two cards, 331,942 local columns per rank, was priced from the
#: single-card core plus :data:`SAMEHOST_RANK_BYTES_PER_CELL` at 22,705 MiB
#: (25,907 MiB with the margin), so the run declared 26,000 MiB to the box
#: lease; each card peaked at 29,538 MiB, and the pool admitted other jobs to
#: those cards against 3.5 GB that was not there.  The slope two ranks on ONE
#: card measured does not see what a rank on its own card holds (its own
#: context, pool arena and halo staging), so a rank is never priced below the
#: line through its card's measured peak.
SAMEHOST_RANK_PEAKS: tuple[SameHostRankPeak, ...] = (
    SameHostRankPeak(
        multiprocessors=188, levels=55, local_cells=331_942, peak_mib=29_538.0,
        receipt=("x1.655362 30 km globe, 2 cards, 24 h, GFS 2026-10-22 12Z, ArWen physics, fast numerics, "
                 "the hex 0.4.5 multi-card fix + gpuwm 2.9.5; the pool over-budget record "
                 "(nvidia-smi, the larger of the two cards), 2026-10-24")),
    # The single-card loop on the same case and card: its row predicts 39,877 MiB (43,080 MiB with
    # the margin) and the run peaked at 48,032 MiB.  Priced only into the lease estimate
    # (woof.hex.drivers.samehost_forecast_v841.lease_vram_mib), not the single-card admission.
    SameHostRankPeak(
        multiprocessors=188, levels=55, local_cells=655_362, peak_mib=48_032.0, ranks=1,
        receipt=("x1.655362 30 km globe, 1 card, 24 h, GFS 2026-10-22 12Z, ArWen physics, fast numerics, "
                 "the hex 0.4.5 multi-card fix + gpuwm 2.9.5; the pool over-budget record "
                 "(nvidia-smi), 2026-10-24")),
)


def _through_measured_rank_peaks(model: ShapedFootprintModel, *, single_card: bool = False) -> ShapedFootprintModel:
    """``model`` with its per-column slope raised so it is never below a measured rank peak."""

    for peak in SAMEHOST_RANK_PEAKS:
        if ((peak.ranks == 1) != single_card
                or peak.multiprocessors != model.card.multiprocessors or peak.levels != model.levels
                or model.predict_bytes(peak.local_cells) >= peak.peak_mib * MIB):
            continue
        cells = peak.local_cells
        slope = (peak.peak_mib * MIB - float(model.core_bytes) - float(model.tiled_bytes(cells))
                 - float(model.restated_bytes_per_cell) * cells) / cells
        model = replace(model, bytes_per_cell=slope,
                        provenance=model.provenance + "; MEASURED RANK PEAK: slope "
                        f"{slope:,.1f} B/column through the measured {peak.peak_mib:,.0f} MiB at "
                        f"{cells:,} local columns ({peak.receipt})")
    return model


def samehost_rank_model(model: ShapedFootprintModel, *, ranks: int = 2,
                        process_ranks: bool = False) -> ShapedFootprintModel:
    """Price the selected executor, retaining the thread row's measured slope.

    The 24 h 120 km run on 2026-11-02 (170 SM, 1536 threads/SM,
    55 levels, fast ArWen physics, two processes on one card) held
    22,524 MiB, against the thread row's 8,308 MiB. The process-local
    pools and wide radiation buffers cannot share the thread row's core.
    The whole-device peak is measured; its equal per-rank split is DERIVED
    from two almost equal ranks (21,445 and 21,449 local columns), not a
    second-size fit. Retain the known positive slope and tiled terms, and
    raise the fixed term through that point. Other shapes retain their rows.
    Receipt: tools/device_memory_ledger/process-ranks-20261102.json.
    """
    model = _samehost_thread_rank_model(model, ranks=ranks)
    if (not process_ranks or int(ranks) < 2 or model.configuration != "global"
            or model.card.multiprocessors != 170 or model.card.max_threads_per_sm != 1536
            or model.levels != 55 or model.bytes_per_cell != SAMEHOST_RANK_BYTES_PER_CELL
            or model.restated_bytes_per_cell != 0.0):
        return model
    peak_per_rank = 22_524 * MIB / 2
    # Use the smaller observed rank: the measured pair's sum is never low.
    added_core = max(0.0, peak_per_rank - model.predict_bytes(21_445))
    return replace(model, core_bytes=model.core_bytes + added_core,
                   radiation_chunk_override=8192, shortwave_arrays_override=16,
                   measured=False, derived_from="process-ranks-20261102/170sm",
                   provenance=model.provenance + "; PROCESS RANK CORE: derived equal split of "
                   "the measured 22,524 MiB whole-device peak, 24 h / 144 steps, "
                   "120 km, two process ranks on one RTX 5090, 21,445 + 21,449 local "
                   "columns, 55 levels, fast ArWen physics; one size, retained thread "
                   "slope and tiled growth. Observed shortwave block: 8192 columns x "
                   "112 g-points x 16 arrays x 57 levels x 4 bytes (3192 MiB)")


def _samehost_thread_rank_model(model: ShapedFootprintModel, *, ranks: int = 2) -> ShapedFootprintModel:
    """Price one resident same-host rank from same-host measurements.

    THE BREAKAGE IT PREVENTS (measured 2026-10-12, G3, 4 x RTX PRO 6000, hex
    a4a9bab + engine 7008877b6): global 15 km on four cards, 664,586 local
    columns per rank, bare door.  The previous pricing took the single-card
    global/188sm row and SUBTRACTED 7,017 MiB of CUDA-graph staging that
    same-host ranks do not allocate ("derived, not measured"); it predicted
    76,385 MiB per rank, the door admitted, every card filled to 94.9-96.9 GB
    by step 5 and rank 0 died out of memory at step 43 (pool 96,598,311,936
    bytes, a 2,635,825,152-byte limiter temporary unmappable): at least
    98,088 MiB with the 3.37 GiB measured outside the pool.  A same-host rank
    is HEAVIER per column than the single-card loop, not lighter: one 30 km
    rank of 655,362 columns runs out of memory at 97.7 GB where the
    single-card door peaks at 83.8 GB (15km-speed lane).

    The row: the single-card core and tiled workspaces, and a slope fitted
    so the line passes through the largest same-host peak measured
    (:data:`SAMEHOST_RANK_ENVELOPE_PEAK_BYTES`).  It is an ENVELOPE through
    one rank size, used for bare and armed ranks alike: the one bare
    same-host point (above) lies above the armed line minus the rollback
    term, so bare ranks are not given the rollback discount.  It predicts
    124,860 MiB at 664,586 columns (measured >= 98,088, refused either way
    on a 96 GB card) and 63,842 MiB at 327,681 (measured 57,533-61,345).
    A bare same-host fit at a second rank size replaces it.  Other cards
    keep their rows: no same-host rank has been measured on them, and their
    smaller pools strand less (30 km on four 32 GiB cards peaked 31.6 GiB).
    """
    if (model.configuration == "global"
            and model.bytes_per_cell == CURRENT_GLOBAL_ROW["bytes_per_cell"]
            and model.restated_bytes_per_cell == 0.0):
        # Today's build (CURRENT_GLOBAL_ROW, measured or derived for this card):
        # the rank carries the card's single-card core and tiled workspaces and
        # the measured same-host slope per local column.
        # The measured 2-rank peak line (SAMEHOST_RANK_PEAKS) prices a rank that
        # shares the run with others; a run of ONE rank is not raised to it.
        # Breakage: extrapolated to one 1,216,922-column rank it refused a
        # 96 GB card the single-card measurements admit.
        through = _through_measured_rank_peaks if int(ranks) > 1 else (lambda value: value)
        if model.bytes_per_cell >= SAMEHOST_RANK_BYTES_PER_CELL:
            return through(model)
        return through(replace(model, bytes_per_cell=SAMEHOST_RANK_BYTES_PER_CELL,
                       rollback_bytes_per_cell=0.0, measured=model.measured,
                       derived_from=model.derived_from,
                       provenance=model.provenance + "; SAME-HOST RANK: "
                       f"{SAMEHOST_RANK_BYTES_PER_CELL:,.1f} B per local column, measured "
                       "with two ranks on one RTX 5090 at x1.40962 and x1.163842 "
                       "(hex/mem-census-cuts); bare and armed ranks priced alike"))
    row = SHAPED_ROWS["global/188sm"]
    if (model.configuration != "global" or model.card.multiprocessors != 188
            or model.bytes_per_cell != row["bytes_per_cell"]
            or model.core_bytes != row["core_bytes"]):
        return model
    cells = SAMEHOST_RANK_ENVELOPE_LOCAL_CELLS
    slope = (SAMEHOST_RANK_ENVELOPE_PEAK_BYTES - float(model.core_bytes)
             - float(model.tiled_bytes(cells))) / cells
    return replace(model, bytes_per_cell=slope, restated_bytes_per_cell=0.0,
                   rollback_bytes_per_cell=0.0, measured=True,
                   derived_from="samehost-rank-envelope/188sm",
                   provenance=model.provenance + "; SAME-HOST RANK ENVELOPE: slope "
                   f"{slope:,.1f} B/column through the largest measured same-host rank "
                   f"peak ({SAMEHOST_RANK_ENVELOPE_PEAK_BYTES / MIB:,.0f} MiB at "
                   f"{cells:,} local columns, 15 km on 8 cards); bare and armed "
                   "ranks priced alike; one rank size, not a two-size fit")


def _current_global_model() -> ShapedFootprintModel:
    """The measured row of today's build (:data:`CURRENT_GLOBAL_ROW`)."""

    row = CURRENT_GLOBAL_ROW
    return ShapedFootprintModel(
        core_bytes=float(row["core_bytes"]),
        bytes_per_cell=float(row["bytes_per_cell"]),
        card=KNOWN_CARDS[str(row["card"])],
        configuration=str(row["configuration"]),
        provenance=str(row["provenance"]),
        measured=bool(row["measured"]),
    )


def _row_model(key: str) -> ShapedFootprintModel:
    row = _SHAPED_ROWS[key]
    return ShapedFootprintModel(
        core_bytes=float(row["core_bytes"]),
        bytes_per_cell=float(row["bytes_per_cell"]),
        card=KNOWN_CARDS[str(row["card"])],
        configuration=str(row["configuration"]),
        provenance=str(row["provenance"]),
        measured=bool(row["measured"]),
        restated_bytes_per_cell=(
            STACK_RESTATEMENT_BYTES_PER_CELL
            if row["stack"] == "proof-2026-08"
            else 0.0
        ),
    )


#: The row of record: the 170 SM card, the global configuration, today's
#: build (:data:`CURRENT_GLOBAL_ROW`).  It is the DEFAULT and the derivation
#: reference, not a universal answer -- the door reads the card and
#: re-selects.  The 2026-08 proof row it replaced is ``_row_model("global/170sm")``.
FOOTPRINT_MODEL = _current_global_model()


# Whole-device stage high waters, including live and retained CuPy blocks,
# diagnostic/GF temporaries and history capture. Re-derived by the regression
# from tools/device_memory_ledger/admission-stage-peaks-20261017.json.
# The 24 km case commits 60 steps; 22 km commits 360 with 3-hour history.
LARGE_GLOBAL_STAGE_PEAK_BYTES = (
    ('construct', 32_679_198_720, 38_960_168_960),
    ('cuda_context', 32_907_788_288, 39_230_701_568),
    ('dynamics.solve_diagnostics', 72_418_131_968, 91_107_950_592),
    ('history.capture', 70_121_750_528, 85_101_707_264),
    ('physics._run_cumulus', 73_825_320_960, 96_763_969_536),
    ('physics._run_noahmp', 65_426_227_200, 88_067_080_192),
    ('physics._run_radiation', 65_426_227_200, 88_067_080_192),
    ('physics._run_sfclay', 65_426_227_200, 88_067_080_192),
    ('physics._run_ysu', 65_426_227_200, 88_067_080_192),
    ('step', 75_119_263_744, 96_763_969_536),
)


def _with_large_global_census(model: ShapedFootprintModel) -> ShapedFootprintModel:
    if (model.card.multiprocessors != 188 or model.card.max_threads_per_sm != 1536
            or model.levels != 55):
        return model
    return replace(model,
        stage_peak_fits=tuple(StagePeakFit(stage, (1_022_592, 1_216_922), (a, b))
                             for stage, a, b in LARGE_GLOBAL_STAGE_PEAK_BYTES),
        radiation_chunk_override=8192, shortwave_arrays_override=16,
        provenance=(
            "MEASURED large-global stage envelope, 2026-10-17, 188 SM / 1536 threads, "
            "55 levels, fast ArWen physics, one same-host rank, graphs off: "
            "1,022,592 cells / 60 steps and 1,216,922 cells / 360 steps. "
            "Includes dynamics diagnostics workspace, GF convection scratch, "
            "retained CuPy pool blocks, outside-pool memory and history staging. "
            "Maximum of two-point stage fits, extrapolated outside these sizes, "
            "and the existing smaller-mesh shaped floor. The placement margin "
            "prices the observed 8192-column, 16-array shortwave request. "
            "Evidence: tools/device_memory_ledger/admission-stage-peaks-20261017.json. "
            "Smaller-mesh floor provenance: " + model.provenance))


def model_for_card(
    card: CardProfile | None = None,
    configuration: str = "global",
    levels: int = MODEL_VERTICAL_LEVELS,
    *,
    rollback_armed: bool = False,
) -> ShapedFootprintModel:
    """The footprint row for this card and configuration.

    Measured if this card has been measured; DERIVED, and labelled so,
    otherwise.  This is the function the borrowed-row defect was open for: the retired
    module had per-card rows and no caller, so a 10 GiB desktop was priced
    with a 32 GiB card's fixed term and refused two meshes it had been
    measured running.
    """

    rollback = ROLLBACK_ARMED_BYTES_PER_CELL if rollback_armed else 0.0
    if card is None:
        card = REFERENCE_CARD
    key = row_key(configuration, card)
    if configuration == "global":
        # Today's build: measured on the 170 SM card (CURRENT_GLOBAL_ROW),
        # DERIVED for every other card by the two card-scaled mechanisms
        # below.  The earlier global rows in _SHAPED_ROWS priced earlier
        # builds and stay as their record.
        reference = _current_global_model()
        if card.multiprocessors == reference.card.multiprocessors:
            return replace(reference, card=card, levels=int(levels),
                           rollback_bytes_per_cell=rollback)
        return _with_large_global_census(_derived_model(
            reference, row_key("global", REFERENCE_CARD), card,
            configuration, levels, rollback))
    if key in _SHAPED_ROWS:
        model = _row_model(key)
        if levels != model.levels:
            model = ShapedFootprintModel(
                core_bytes=model.core_bytes,
                bytes_per_cell=model.bytes_per_cell,
                card=model.card,
                configuration=model.configuration,
                provenance=model.provenance,
                levels=int(levels),
                measured=model.measured,
                restated_bytes_per_cell=model.restated_bytes_per_cell,
            )
        # A row is measured on ONE card; if the caller hands us the same SM
        # count under a different name, the arithmetic is identical and the
        # name is the caller's.
        return ShapedFootprintModel(
            core_bytes=model.core_bytes,
            bytes_per_cell=model.bytes_per_cell,
            card=card,
            configuration=model.configuration,
            provenance=model.provenance,
            levels=int(levels),
            measured=True,
            restated_bytes_per_cell=model.restated_bytes_per_cell,
            rollback_bytes_per_cell=rollback,
        )

    reference_key = row_key(configuration, REFERENCE_CARD)
    if reference_key not in _SHAPED_ROWS:
        raise KeyError(
            f"no measured row for configuration {configuration!r} on any card, "
            "so nothing can be derived for "
            f"{card.name!r}; add a measured row before admitting on it"
        )
    reference = _row_model(reference_key)
    return _derived_model(reference, reference_key, card, configuration, levels, rollback)


def _derived_model(reference: ShapedFootprintModel, reference_key: str,
                   card: CardProfile, configuration: str, levels: int,
                   rollback: float) -> ShapedFootprintModel:
    """``reference`` rescaled to ``card`` by the two card-scaled mechanisms."""

    local_store_saving = WIDEST_LAUNCHED_LOCAL_FRAME_BYTES * (
        REFERENCE_CARD.resident_threads - card.resident_threads
    )
    radiation_saving = shortwave_workspace_bytes(
        REFERENCE_CARD, levels
    ) - shortwave_workspace_bytes(card, levels)
    core = float(reference.core_bytes) - float(local_store_saving) - float(
        radiation_saving
    )
    if core < 0.0:
        core = float(reference.core_bytes)
    return ShapedFootprintModel(
        core_bytes=core,
        bytes_per_cell=reference.bytes_per_cell,
        restated_bytes_per_cell=reference.restated_bytes_per_cell,
        rollback_bytes_per_cell=rollback,
        card=card,
        configuration=configuration,
        levels=int(levels),
        measured=False,
        derived_from=reference_key,
        provenance=(
            f"DERIVED, NOT MEASURED: no per-allocation ledger arm exists for "
            f"{card.multiprocessors} SM on the {configuration} configuration, "
            f"so this row rescales the {reference_key} core by the two "
            "mechanisms that are known and measured to scale with the card -- "
            "the CUDA per-context local-memory backing store (widest launched "
            f"frame {WIDEST_LAUNCHED_LOCAL_FRAME_BYTES} B x resident threads, "
            "the upper bound CUDA prices, so the saving is understated and the "
            "row is conservative) and the RRTMG shortwave chunk width.  "
            "Checked against the two cards that DO have their own "
            "measurement, this derivation over-predicts by 182.7 MiB on the "
            "70 SM part and 490.8 MiB on the 68 SM part -- conservative on "
            "both, which is the direction a gate needs.  Slope is the "
            "reference's: the slope is a property of the build.  One per-allocation ledger arm "
            "on this card replaces this row"
        ),
    )


# ---------------------------------------------------------------------------
# the ONE admission sum
# ---------------------------------------------------------------------------
def required_free_bytes(
    cells: int,
    model: ShapedFootprintModel | None = None,
    margin_bytes: int | None = None,
) -> int:
    """Free device bytes this mesh needs on this model: the ONE admission sum.

    ``predicted peak + margin``, rounded once.  The door's verdict, the
    driver argv the door builds, and the per-mesh floor the mesh binding
    installs all call this function; a test asserts they carry the same
    number to the byte.

    The margin is the model's own -- two named, measured components, not a
    flat constant.  Passing ``margin_bytes`` overrides it, which is what
    ``--headroom-mib`` does and why that flag now reports the model's figure
    as its default rather than 512 MiB.
    """

    model = FOOTPRINT_MODEL if model is None else model
    return model.required_bytes(int(cells), margin_bytes)


def max_fitting_cells(price, free_bytes: int, upper: int, *, lower: int = 1, below_price=None) -> int:
    """Largest fit in a monotone pricing range, with an optional estimate below it."""
    low, high = lower - 1, upper
    while low < high:
        mid = (low + high + 1) // 2
        if price(mid) <= free_bytes:
            low = mid
        else:
            high = mid - 1
    if low >= lower:
        return low
    if below_price is not None and lower > 1:
        return max_fitting_cells(below_price, free_bytes, min(upper, lower - 1))
    return 0


def pool_pressure_budget(free_bytes: int, total_bytes: int) -> int:
    """The part of current free memory usable before the pool pressure threshold."""
    from .device_memory_release import POOL_PRESSURE_FREE_FRACTION

    return max(0, free_bytes - math.ceil(total_bytes * POOL_PRESSURE_FREE_FRACTION))


def pool_pressure_verdict(price, required_bytes: int, free_bytes: int, total_bytes: int,
                          upper: int, *, lower: int = 1, below_price=None) -> dict:
    from .device_memory_release import POOL_PRESSURE_FREE_FRACTION

    budget = pool_pressure_budget(free_bytes, total_bytes)
    return {
        'pool_pressure': required_bytes > budget,
        'pool_pressure_free_fraction': POOL_PRESSURE_FREE_FRACTION,
        'full_speed_budget_bytes': budget,
        'cells_that_run_at_full_speed': max_fitting_cells(price, budget, upper,
                                                        lower=lower, below_price=below_price),
    }


def full_speed_limit_words(pressure, levels: int) -> str:
    fitted = pressure['cells_that_run_at_full_speed']
    if fitted:
        return f'Estimated full-speed limit is {fitted:,} cells at {levels} levels on this card.'
    return f'This estimate finds no mesh at {levels} levels within the full-speed budget on this card.'


#: The physics routes a member can be priced for.  Every footprint row above was measured on the ArWen route
#: (route A); the MPAS route (``woof.hex.mpasphys``, the hex default since 0.4.6) holds more.
PHYSICS_ROUTES = ("arwen", "mpas")


@dataclass(frozen=True)
class RouteRunPeak:
    """One forecast's whole-run peak on its card, measured with nothing else of its own on that card."""

    route: str
    multiprocessors: int
    levels: int
    cells: int
    peak_mib: float
    receipt: str
    #: The physics suite the run used, when its footprint is not the route's general curve.  None: the general
    #: curve (measured on convection_permitting), which also prices every suite with no rows of its own.
    suite: str | None = None
    #: A run that ran out of memory holding this much: a floor at and above its size, never a completed peak, so it
    #: sets no slope (ArWen rows only).
    lower_bound: bool = False
    #: The run had the opt-in non-orographic drag on (``--ngw``): it prices only a run with the drag on (ArWen rows).
    ngw: bool = False
    #: Rank processes of the one member on that card (1: the member alone on one card).
    ranks: int = 1


#: Whole-run peaks of ONE member on the MPAS physics route (fixed step, fast numerics).
#:
#: THE BREAKAGE IT PREVENTS (U-H4, global ensemble cycle, 2026-10-27 00:28Z): ``woof hex global --row
#: global-30km --source gefs --members-per-card auto`` on two RTX PRO 6000 (97,887 MiB) priced each 30 km MPAS
#: member at the ArWen-route floor (43,080 MiB), planned 2 per card, and all four members ran out of memory about
#: 3 min in (CuPy: "Out of memory allocating 432,537,600 bytes (allocated so far: 48,761,238,528 bytes)"); the
#: next 2-member groups met the same end.  One member alone on that card peaked 75,069 MiB.
_CURVE_RECEIPT = "GFS 2023-03-31 12Z, MPAS convection_permitting, fast numerics, 1 h, the global door's own forecast argv, one member alone on an RTX PRO 6000 (97,887 MiB, 188 SM); whole-card nvidia-smi rows of the run's processes every 0.5 s; hex 0.4.14 release measurement, 2026-11-06"

#: A rank's share of ONE member split over eight cards that ran out of memory: a record, never a point on a curve.
#: A rank alone on its card is priced by the rank ledger (:mod:`woof.hex.mpasphys.rank_ledger`), which refuses this
#: shape on 96 GB cards from measured ranks (tests/test_mpas_rank_ledger.py).
#: THE BREAKAGE ITS FIRST MOVE PREVENTED (uniform MPAS-physics globes on one 96 GB card, 2026-11-15): as a point on
#: the one-member curve it set the slope past 655,362 cells at 0.436 MiB a cell (0.480 with the margin), about six
#: times the slope one card was measured at, so the forecast door refused before the forecast a 28 km globe
#: (751,272 cells) as a 110,515.9 MiB footprint, 25 km (942,432) as 202,288.9 MiB and 22 km (1,216,922) as
#: 334,067.4 MiB.  THE BREAKAGE ITS SECOND MOVE PREVENTS (8 x RTX PRO 6000, 2026-11-25): left on the curve a rank
#: was priced on, the same slope priced a 2-card rank of the 15 km globe (1,319,249 columns) at 487,536,348,137
#: bytes, more than the 265,911,841,909 the whole mesh was priced at on one card.
MPAS_RANK_SHARE_PEAK = RouteRunPeak(
    route="mpas", multiprocessors=188, levels=55, cells=737_281,
    peak_mib=102_000_000_000 / MIB,
    receipt=("10 km x1.5898242, 5,898,242 cells, 55 levels, eight 96 GB cards; "
             "ranks held 99.5/100.0 GB and requested another 1.61 GB, 2026-11-01. "
             "102 GB is a failed-allocation lower bound, not a completed-run peak. "
             "737,281 is ceil(global cells/8), an owned-share estimate, not a measured halo extent. "
             "Applying this conservative floor to local cells also charges for their halos. "
             "Source: HEX-GLOBAL-10KM-RESULT.md, MPAS physics memory result"))

_ONE_CARD_RECEIPT = ("uniform quasi-uniform globe from the mesh generator, GFS 2026-06-21 12Z, 6 h with hourly history, "
                     "MPAS convection_permitting, fast numerics, one member alone on an RTX PRO 6000 Blackwell Server "
                     "(97,887 MiB, 188 SM) through the hosted global door; the card's peak from 1 s samples of the "
                     "forecast's process group; woof hex 0.4.14 on gpuwm 2.9.13, 2026-11-15")

#: One-card whole runs of uniform globes, 2026-11-15.
MPAS_ONE_CARD_PEAKS_20261115: tuple[RouteRunPeak, ...] = (
    RouteRunPeak(route="mpas", multiprocessors=188, levels=55, cells=654_432, peak_mib=59_318.0,
                 receipt="30 km, 654,432 cells; " + _ONE_CARD_RECEIPT),
    RouteRunPeak(route="mpas", multiprocessors=188, levels=55, cells=700_362, peak_mib=62_778.0,
                 receipt="29 km, 700,362 cells; " + _ONE_CARD_RECEIPT),
)

MPAS_ROUTE_RUN_PEAKS: tuple[RouteRunPeak, ...] = (
    # Re-measured on the 0.4.14 tree (hex 0.4.14, 2026-11-06).  THE BREAKAGE IT PREVENTS: the 0.4.8 points
    # (12,664 MiB at 40,962 cells, 75,069 MiB at 655,362) priced a 120 km member at 17.97e9 bytes for a 9.2 GB peak,
    # so smaller cards were refused and every planner and site price derived from the curve was about 2x high.
    RouteRunPeak(
        route="mpas", multiprocessors=188, levels=55, cells=40_962, peak_mib=9_162.0,
        receipt="x1.40962 120 km global-120km row (rerun 9,154 MiB); " + _CURVE_RECEIPT),
    RouteRunPeak(
        route="mpas", multiprocessors=188, levels=55, cells=163_842, peak_mib=18_136.0,
        receipt="x1.163842 60 km global-60km row; " + _CURVE_RECEIPT),
    RouteRunPeak(
        # The larger of two runs: 1 h peaked 60,372 MiB, 6 h 61,522 MiB.  Both peaks fall in the first hour (the
        # 6 h run held at most 53,374 MiB from then on), so this is run-to-run spread of the early peak, not growth;
        # the curve takes the higher one (60 km: 1 h 18,136 MiB, 6 h 18,134 MiB).
        route="mpas", multiprocessors=188, levels=55, cells=655_362, peak_mib=61_522.0,
        receipt=("x1.655362 30 km global-30km row, the larger of a 1 h run (60,372 MiB) and a 6 h run (61,522 MiB, "
                 "its peak in the first hour); " + _CURVE_RECEIPT)),
    *MPAS_ONE_CARD_PEAKS_20261115,
    # The RRFS hrrrv5 suite (59 levels; TEMPO, MYNN-EDMF, RUC land, GSL drag) holds more than the general curve.
    # THE BREAKAGE IT PREVENTS (hex 0.5.0, 2026-11-09): the forecast door priced a 30 km hrrrv5 member from the
    # convection_permitting curve scaled by 59/55 levels, 76,122,381,353 bytes (72,596 MiB), and the run peaked
    # 86,834 MiB; a card with 80 GB free was admitted and would have run out of memory.  120 km: 9,829 MiB on the
    # general curve against 13,228 MiB measured.  A suite with rows of its own is priced from them
    # (:func:`route_run_curve_mib`).  Cross-check, not a row: the 60 km hrrrv5 globe (163,842 cells) ran in about
    # 27 GB with strict numerics; the line through these two points gives 27,949 MiB there.
    RouteRunPeak(
        route="mpas", multiprocessors=170, levels=59, cells=40_962, peak_mib=13_228.0, suite="hrrrv5",
        receipt=("x1.40962 120 km, 59 levels, RRFS hrrrv5 (44c0849 pin), dt 720 s, 12 steps with radiation at steps "
                 "0, 5 and 10, fast numerics, one RTX 5090 (170 SM), the mesh as one rank; whole-card nvidia-smi rows "
                 "every 0.5 s; hex 0.4.14 release measurement, 2026-11-06 (the single run of the co-tenant rank row)")),
    RouteRunPeak(
        route="mpas", multiprocessors=188, levels=59, cells=655_362, peak_mib=86_834.0, suite="hrrrv5",
        receipt=("x1.655362 30 km, 59 levels, RRFS hrrrv5, GFS 2023-03-31 12Z, dt 180 s, 1 h (20 steps), fast "
                 "numerics, hex 0.5.0, one member alone on an RTX PRO 6000 (97,887 MiB, 188 SM); the card's "
                 "nvidia-smi row every 2 s; 2026-11-09")),
    # The 24 km globe on one card, measured: the first one-card run past 700,362 cells.  THE BREAKAGE IT PREVENTS
    # (8 x RTX PRO 6000, woof hex 0.6.2, 2026-11-25): the door refused x1.1024002 on one 96 GB card as a 98,678 MiB
    # ask, its curve projected from 700,362 cells (89,707 MiB) plus the margin; the run was then measured and the
    # card held 94,049 MiB, 4,342 MiB over the projection.  A 24.3 to 24.8 km mesoscale_reference globe (957,000 to
    # 1,002,000 cells) was admitted on that card with under a tenth of its peak to spare.  The run completes on a
    # 97,887 MiB card and the door still refuses it there: what is left over the peak (2,644 MiB of the 96,693 an
    # empty card reports free) is under ROUTE_RUN_MARGIN, which is this row's price like every other's.
    RouteRunPeak(
        route="mpas", multiprocessors=188, levels=55, cells=1_024_002, peak_mib=94_049.0, suite="mesoscale_reference",
        receipt=("x1.1024002 24 km, 55 levels, MPAS mesoscale_reference, GFS 2026-11-25 12Z, dt 120 s, 1 h (30 steps, "
                 "radiation at steps 0 and 15, one history frame), fast numerics, woof hex 0.6.2 on woof 3.0.6, one "
                 "context alone on an empty RTX PRO 6000 Blackwell Server (97,887 MiB, 188 SM), cached pool blocks "
                 "returned at every physics boundary (GPUWM_HEX_RELEASE_HEADROOM=1, "
                 "GPUWM_HEX_POOL_RELEASE_MIN_BYTES=0: 223 returns, none kept), both memory gates held open for the "
                 "measurement; the card's nvidia-smi row every 1 s: one sample at 94,049 MiB, every other at or under "
                 "88,079; 2026-11-26")),
    # The 60 km globe on one card on the same suite and build.  THE BREAKAGE IT PREVENTS (a rented 8-card machine, 26 Nov 2026,
    # woof hex global --row global-60km --devices 0): the suite had no row of its own below 24 km, so x1.163842 was
    # priced from the general curve (18,136 MiB, a convection_permitting run on hex 0.4.14) plus the margin,
    # 20,918,671,770 bytes, and its forecast process held 20,092 MiB: 142 MiB over the whole price, the margin used
    # up by what the suite holds beyond the general curve.
    RouteRunPeak(
        route="mpas", multiprocessors=188, levels=55, cells=163_842, peak_mib=20_092.0, suite="mesoscale_reference",
        receipt=("x1.163842 60 km global-60km row, 55 levels, MPAS mesoscale_reference, GFS 2026-11-25 12Z, 1 h with "
                 "hourly history, fast numerics, woof hex 0.6.2 tree with the 0.7.0 admission files, one context on "
                 "an RTX PRO 6000 Blackwell Server (97,887 MiB, 188 SM) through the global door's --devices 0; the "
                 "forecast process's own nvidia-smi compute-apps row every 1 s (20,092 MiB; the same run before "
                 "the change, 20,044 MiB, forecast identical variable for variable); 2026-11-26")),
)
_ARWEN_TEMPO_RECEIPT = ("x1.163842 60 km global-60km row, GFS 2026-11-25 12Z, tempo_edmf on the WOOF-ArWen route, 1 h with "
                        "history every 30 min, fast numerics, the woof hex 0.7.0 candidate with the suite speed fold "
                        "(perf/070-dycore-mynn-speed-2) on woof rel/3.0.8-candidate with perf/308-satmedmf-sas-speed, "
                        "one forecast alone on an RTX 5090 (32,607 MiB, 170 SM) under an exclusive pool lease; the "
                        "card's nvidia-smi memory.used every 1 s; 2026-11-26 (one 32 GB card host, the speed fold's run records)")

_ARWEN_120_RECEIPT = ("x1.40962 120 km global-120km row, GFS 2026-11-25 12Z, tempo_edmf on the WOOF-ArWen route, fast "
                      "numerics, the woof hex 0.7.0 candidate on woof rel/3.0.8-candidate, one forecast alone on an "
                      "RTX 5090 (32,607 MiB, 170 SM) under a pool lease; the card's nvidia-smi memory.used every 1 to "
                      "2 s; 2026-11-27 and 28 (the drag, lid and speed folds' run records)")
_ARWEN_96_RECEIPT = ("x1.163842 60 km global-60km row, GFS 2026-11-25 12Z, l127-v3, tempo_edmf on the WOOF-ArWen route, 3 h "
                     "(72 steps, 4 frames), rc 0, the global door's forecast stage alone on an empty card (mesh, static "
                     "and init on the host's CPUs), the woof hex 0.7.0 candidate wheel 791927450 with woof 3.0.8 "
                     "packet ea645aa438; one 96 GB card (97,887 MiB, 188 SM); the card's nvidia-smi memory.used every "
                     "2 s, CUDA context included; 2026-11-30 (box V96A-1130, rows H2 and H2b)")
_ARWEN_NGW_RECEIPT = ("the opt-in non-orographic drag on (--ngw), the 0.7.0 fold wheel of the drag; whole-card "
                      "nvidia-smi every 2 s; 2026-11-28 (the drag's check and fix records)")

#: Whole-run peaks of ONE tempo_edmf member alone on one card on the ArWen route (the engine-column suites).
#:
#: THE BREAKAGE IT PREVENTS (hex 0.7.0 suite speed fold, RTX 5090, 26 Nov 2026): the one-card door priced 60 km L127
#: tempo_edmf from the 55-level general row scaled by levels, predicted 25,114.3 MiB + 3,961.8 MiB margin, and
#: admitted it on a card with 31,642.6 MiB free; both trees ran out of memory (the candidate at step 0: "Out of
#: memory allocating 2,164,025,344 bytes (allocated so far: 30,401,311,232 bytes)"; the fold after 252 s, the card
#: at 31,990 MiB). The same row priced 60 km L55 at 14,001 MiB where the runs held 21,106 to 24,288. A suite with
#: rows here is never priced under its own curve plus ROUTE_RUN_MARGIN; the rank ledger's ArWen row prices process
#: ranks (it charges a fitted 11.6 GB a card that one context alone does not hold: 33,772 MiB at 60 km L55, which
#: ran in 24,288), so it is not this price.
#:
#: THE BREAKAGE ITS 120 KM ROWS PREVENT (hex 0.7.0, 28 Nov 2026): with one mesh size a level count, a 120 km run was
#: priced at a quarter of the 60 km row (the row scaled through zero columns), which drops what does not scale with
#: the mesh, so the footprint row bound: 120 km L127 was priced 14,044 MiB required against card peaks of 19,428 to
#: 19,560 MiB, and 21,040 with the drag's store against 26,614; a card with room between the price and the peak
#: admitted a run that then ran out of memory. :func:`arwen_column_level_line` prices every size and level count
#: from these runs.
ARWEN_ROUTE_RUN_PEAKS: tuple[RouteRunPeak, ...] = (
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=163_842, peak_mib=27_181.0, suite="tempo_edmf",
        receipt=("55 levels, the largest of nine runs alone on an empty card, rc 0: 1 h 21,106, 24,288 and 27,181 "
                 "(res/t60-B, t60-B2, tl60-B), 24 h 24,754 (x60-B), 1 h 23,873, 23,372, 23,474 (o-t-X, r308-e0, "
                 "r308-e1, later engine builds of the same tree), 6 h 23,474 and 23,438 (the NGW check's base and fold "
                 "wheels with the drag off); " + _ARWEN_TEMPO_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=59, cells=163_842, peak_mib=23_392.0, suite="tempo_edmf",
        receipt="59 levels (res/t59-B), rc 0; " + _ARWEN_TEMPO_RECEIPT),
    # Measured on a 188 SM card. It replaces the floor of a run that ran out of memory on a 32 GB card with the card
    # at 31,990 MiB (res/t127-B, 252 s; res/t127-C at step 0). The rows are priced whatever card they were measured
    # on; this card's per-context local-memory store (resident threads times the widest launched frame) is about
    # 190 MiB larger than a 170 SM card's, so on a 170 SM card the row reads high by that much (the safe side).
    RouteRunPeak(
        route="arwen", multiprocessors=188, levels=127, cells=163_842, peak_mib=45_256.0, suite="tempo_edmf",
        receipt=("127 levels, drag off, integration 175.3 s, whole-card peak 45,256 MiB; " + _ARWEN_96_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=127, cells=40_962, peak_mib=19_560.0, suite="tempo_edmf",
        receipt=("127 levels (l127-v2, 45 km lid, and l127-v3, 66.3 km lid), the largest of nine records, rc 0: 6 h "
                 "and 24 h runs 19,428 and 19,428, 24 h 19,484, 1 h 19,422 and 19,292 (the last with a 32,768-column "
                 "RRTMGP chunk), and three pool leases of several 1 h to 12 h runs each, l127-v3 among them, "
                 "19,488, 19,528 and 19,560; " + _ARWEN_120_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=40_962, peak_mib=14_370.0, suite="tempo_edmf", ngw=True,
        receipt=("55 levels, 2 h, the default amplitude, rc 0 (check c55-1c-on); " + _ARWEN_NGW_RECEIPT + "; "
                 + _ARWEN_120_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=163_842, peak_mib=23_630.0, suite="tempo_edmf", ngw=True,
        receipt=("x1.163842 60 km, 55 levels, 6 h, the default amplitude, rc 0 (check a-fold-on); "
                 + _ARWEN_NGW_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=127, cells=40_962, peak_mib=26_614.0, suite="tempo_edmf", ngw=True,
        receipt=("127 levels (l127-v2), the largest of six runs, 1 h to 24 h at amplitudes 0.13e-3 to 3e-3, rc 0: "
                 "23,808, 23,828, 26,486, 26,538, 26,558 and 26,614 (the drag's store is kept only while the card has "
                 "room); " + _ARWEN_NGW_RECEIPT + "; " + _ARWEN_120_RECEIPT)),
    # The drag's store scales with the card's resident threads: about 930 MiB more on this 188 SM card than on a
    # 170 SM card at 127 levels, so on a 170 SM card the row reads high by that much (the safe side).
    RouteRunPeak(
        route="arwen", multiprocessors=188, levels=127, cells=163_842, peak_mib=53_140.0, suite="tempo_edmf", ngw=True,
        receipt=("127 levels, the drag on (--ngw, the default amplitude), integration 158.0 s, whole-card peak 53,140 "
                 "MiB; " + _ARWEN_96_RECEIPT)),
)

_GFS_V17_RECEIPT = ("gfs_v17 on the WOOF-ArWen route, global row from the GFS 2024-05-21 00Z start, fast numerics, the gfs_v17 "
                    "start and its GFS-format history on, one forecast alone on one card; the card's nvidia-smi "
                    "memory.used (whole card, CUDA context and allocator pool included) every 0.5 to 2 s")

#: Whole-run peaks of ONE gfs_v17 member alone on one card on the ArWen route, under two keys: ``gfs_v17`` (the default
#: GFS physics state, binary64) and ``gfs_v17:binary32`` (``WOOF_GFS_V17_FP32_POOL=1``, the state in binary32; fast
#: numerics only), chosen by :func:`admission_suite`.
#:
#: THE BREAKAGE IT PREVENTS (woof hex 0.7.0 with gfs_v17, 1 Dec 2026): with no rows of its own a gfs_v17 run was priced
#: from the general curve, so at 60 km and 55 levels a 32 GB card was admitted for the default binary64 state, whose
#: run holds 37,713 MiB: it would run out of memory part-way through.  Priced from these runs the door refuses that card
#: by name and names the switch that runs there (the binary32 state, 28,847 MiB) and what the run needs free.  Runs on
#: the candidate's own code where they exist; the 60 km points were measured on the tree before the fold (a 5-day run
#: of the binary64 state on that tree held 45,191 MiB on a 96 GB card, the allocator keeping its pool while the card
#: had room; that peak fits a 48 GB card).
ARWEN_GFS_V17_RUN_PEAKS: tuple[RouteRunPeak, ...] = (
    RouteRunPeak(
        route="arwen", multiprocessors=188, levels=55, cells=163_842, peak_mib=37_713.0, suite="gfs_v17",
        receipt=("x1.163842 60 km, 55 levels, 360 s, 6 h (60 steps), rc 0, 0 non-finite; one 96 GB card "
                 "(97,887 MiB, 188 SM); 1 Dec 2026; " + _GFS_V17_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=127, cells=40_962, peak_mib=29_116.0, suite="gfs_v17",
        receipt=("x1.40962 120 km, --vertical-spec gfs-v17-l127 (127 levels, 79.3 km lid), 720 s, 24 h (120 steps, "
                 "25 frames), rc 0, 0 non-finite; one 32 GB card (32,607 MiB, 170 SM), pool lease peak; 1 Dec 2026; "
                 + _GFS_V17_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=148, levels=127, cells=163_842, peak_mib=74_342.0, suite="gfs_v17",
        receipt=("x1.163842 60 km, --vertical-spec gfs-v17-l127, 360 s, 24 h (240 steps, 25 frames), rc 0, 0 non-finite, "
                 "with the longwave level-temperature guard for two top layers under the table's lowest pressure; one "
                 "179 GiB card (183,359 MiB, 148 SM); 1 Dec 2026 (the tree before the fold held 90,867 MiB in 2 h and "
                 "94,573 MiB in 24 h at this shape); " + _GFS_V17_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=188, levels=55, cells=163_842, peak_mib=28_847.0, suite="gfs_v17:binary32",
        receipt=("x1.163842 60 km, 55 levels, 360 s, 6 h (60 steps), WOOF_GFS_V17_FP32_POOL=1, rc 0, 0 non-finite; "
                 "one 96 GB card (97,887 MiB, 188 SM); on one 32 GB card (32,607 MiB, 170 SM) the candidate's code ran "
                 "the same shape four times, rc 0 (3 h, 1.5 h resumed and 6 h at 360 s; 6 h at 150 s), whole-card peaks 26,668 to 30,548 MiB (the allocator "
                 "keeping its pool while the card had room); 1 Dec 2026; " + _GFS_V17_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=163_842, peak_mib=31_940.0, suite="gfs_v17:binary32",
        lower_bound=True,
        receipt=("x1.163842 60 km, 55 levels, 360 s, 6 h asked, fast numerics (the binary32 state), GFS 4 Dec 2026 00Z, "
                 "the plain global door from a fresh install of the 0.7.5 wheel; one 32 GB card (32,607 MiB, 170 SM, "
                 "31,642.6 MiB free), nothing else on it: scalar sub-steps from the first step, out of card memory "
                 "twice, at 16,560 s and at 12,240 s ('Out of memory allocating 720,905,216 bytes'), the lease's "
                 "processes' peak 31,940 MiB; the same shape from an IFS start (no sub-step) completed holding "
                 "31,092 and 30,886 MiB")),
    # The completed runs that superseded the 0.7.5 floor above (superseded_floors): 0.7.8 ran the same start, and a
    # second, for 24 h on such a card with nothing else on it (ARWEN_CARD_FITS, the 60 km binary32 row).
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=163_842, peak_mib=28_306.0, suite="gfs_v17:binary32",
        receipt=("x1.163842 60 km, 55 levels, binary32 state, fast numerics, 24 h at 360 s with hourly history, "
                 "sub-stepping from the first step, rc 0, 25 frames each, alone on one 32 GB card (32,607 MiB, 170 SM): "
                 "GFS 4 Dec 2026 00Z held 28,262 MiB and GFS 11 Dec 2026 00Z 28,306 MiB (whole card, every 0.5 s); "
                 "woof hex 0.7.8, woof 3.0.15; 16 Dec 2026")),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=40_962, peak_mib=16_838.0, suite="gfs_v17:binary32",
        receipt=("x1.40962 120 km, 55 levels, 720 s, 3 h straight then 1.8 h + resume + 1.2 h, "
                 "WOOF_GFS_V17_FP32_POOL=1, rc 0; one 32 GB card (32,607 MiB, 170 SM), the lease's processes' peak; "
                 "1 Dec 2026 (at 127 levels and 60 km the tree before the fold held 71,883 MiB in 2 h, under this "
                 "key's price there, which past 55 levels scales the 55-level curve by levels); " + _GFS_V17_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=40_962, peak_mib=18_184.0, suite="gfs_v17",
        receipt=("x1.40962 120 km, 55 levels, 720 s, strict numerics, 3 h straight then 1.8 h + resume + 1.2 h, rc 0; "
                 "one 32 GB card (32,607 MiB, 170 SM), the lease's processes' peak (another strict pair held 16,416 MiB); "
                 "1 Dec 2026; " + _GFS_V17_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=188, levels=55, cells=655_362, peak_mib=79_997.0, suite="gfs_v17:binary32",
        receipt=("x1.655362 30 km, 55 levels, 180 s, 4 h (80 steps, 5 cuda-history + 5 gfs-sfcf frames), "
                 "GPUWM_FWD_SPEED=1 with budgeted fast transport (WOOF_HEX_FAST_TRANSPORT_BUDGET_MB=1536), "
                 "rc 0, 0 non-finite; one 96 GB card (97,887 MiB, 188 SM), 1 s nvidia-smi peak 79,997 MiB "
                 "(78.12 GiB, 17.47 GiB headroom); 5 Dec 2026; " + _GFS_V17_RECEIPT)),
)
ARWEN_ROUTE_RUN_PEAKS = ARWEN_ROUTE_RUN_PEAKS + ARWEN_GFS_V17_RUN_PEAKS

_RRFS_V2_DEV_RECEIPT = ("rrfs_v2_dev on the WOOF-ArWen route, a 3 km zoom globe from the GFS 2026-12-12 12Z start, fast "
                        "numerics, woof 3.0.14, the mesh-plan door's --generate --run, one member alone on one card")

#: Whole-run peaks of ONE rrfs_v2_dev member alone on one card on the ArWen route (zoom globes: 3 km cores on a 96 or
#: 120 km background).
#:
#: THE BREAKAGE IT PREVENTS (woof hex 0.7.7, the site's zoom order, 12 Dec 2026), both ways. With no rows of its own
#: the suite was priced by the forecast door from the footprint row alone, and by mesh-plan from the card's ArWen runs
#: of another suite: on a 32 GB card one arwen_mpas_column run of hex 0.4.4 (128,942 cells, 13,036 MiB), carried
#: cell-linear through zero cells. So the 400 km core (163,522 cells) was admitted by the door at 13,984 MiB and held
#: 21,164 MiB, and the plan's line gave about 19,940; the 650 km core (284,354 cells) was admitted by the door on a
#: 96 GB card at 21,958 MiB and the card held 35,933 MiB. Priced from these runs (arwen_suite_curve_mib,
#: ROUTE_RUN_MARGIN), the door, the plan and the ensemble door ask the same, and no shape is asked under a run of this
#: suite.
ARWEN_RRFS_V2_DEV_RUN_PEAKS: tuple[RouteRunPeak, ...] = (
    RouteRunPeak(
        route="arwen", multiprocessors=142, levels=55, cells=81_215, peak_mib=16_172.0, suite="rrfs_v2_dev",
        receipt=("120 -> 3 km zoom globe, 200 km core at 37.0N 97.0W, 81,215 cells, 3 h at 18 s with hourly history, "
                 "rc 0 in 337 s, 518 maps; one NVIDIA L40S (48 GB, 142 SM); the card's nvidia-smi memory.used every "
                 "2 s, peak 16,172 MiB (the forecast stage; the card holds more where it has room); woof hex 0.7.7 "
                 "wheel cffeadb3; 12 Dec 2026; " + _RRFS_V2_DEV_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=163_522, peak_mib=21_164.0, suite="rrfs_v2_dev",
        receipt=("96 -> 3 km zoom globe, 400 km core at 34.0S 60.0W, 163,522 cells, 1 h at 18 s with hourly "
                 "history, rc 0; one RTX 5090 (32,607 MiB, 170 SM); the forecast stage's processes every 1 s, peak "
                 "21,164 MiB (the door had asked 13,984 MiB); woof hex 0.7.6; global-vr-receipt sha256 "
                 "396760d0ccca0726; 12 Dec 2026; " + _RRFS_V2_DEV_RECEIPT)),
    # The 650 km core on a 96 GB card, from four production runs of 12-13 Dec 2026 (0.7.6 + 3.0.14, fast numerics,
    # 6 h, 284,354 cells, one member alone). The whole card held 35.0 to 35.9 GB through each forecast, about 1.3 GB
    # over the forecast's own processes (34,388 to 34,594 MiB, 1 s samples): the live map conversion on the same card,
    # which the card holds beside the forecast. The door had admitted each at 21,958 MiB.
    RouteRunPeak(
        route="arwen", multiprocessors=188, levels=55, cells=284_354, peak_mib=35_933.0, suite="rrfs_v2_dev",
        receipt=("96 -> 3 km zoom globe, 650 km core, 284,354 cells, 6 h at 18 s with hourly history, status "
                 "complete; one RTX PRO 6000 Blackwell Server (97,312 MiB, 188 SM); the card's memory every 10 s, "
                 "largest of four runs 35,933 MiB (35,663, 35,869, 35,919, 35,933), their forecast processes every "
                 "1 s 34,388 to 34,594 MiB; woof hex 0.7.6; global-vr-receipt sha256 671598fe3f180570; "
                 "12-13 Dec 2026; " + _RRFS_V2_DEV_RECEIPT)),
)
ARWEN_ROUTE_RUN_PEAKS = ARWEN_ROUTE_RUN_PEAKS + ARWEN_RRFS_V2_DEV_RUN_PEAKS

_RRFS_V2_TEMPO_RECEIPT = ("rrfs_v2_tempo_candidate on the WOOF-ArWen route with these --physics keys (mp_tempo, "
                          "convection off, shcu_physics=0, bl_mynnedmf, sf_mynnsfclay, sf_ruc, bl_ysu_gwdo, "
                          "cld_fraction_mynn), --dt 18 with full-step LTS active at max rate 1, hourly deflate-fast "
                          "history, fingerprints off, --no-products --no-store, 1 h, fast numerics with the fast-float "
                          "words; a 48 km globe with a 3 km cap at 37.0N 91.0W (rw_mpas_mesh, morton-xyz-21, the cap "
                          "radius and spacings fitted to the count), 55 levels (tc55-v1), GFS 2026-12-16 12Z; one RTX "
                          "5090 (32,607 MiB, 170 SM) with nothing else on it; the forecast process every 1 s "
                          "(nvidia-smi --query-compute-apps); woof hex 0.7.10, woof 3.0.16; 17 Dec 2026")

#: Whole-run peaks of ONE rrfs_v2_tempo_candidate member alone on one card on the ArWen route.
#:
#: THE BREAKAGE IT PREVENTS (woof hex 0.7.10, an 8-card 32 GB box, 17 Dec 2026). With no rows of its own the suite was
#: priced from the footprint row alone, whose slope (58,267 B a local column) was measured on lighter physics; this
#: suite holds 0.067 to 0.084 MiB a column. A 610,089-cell 48 km to 3 km globe on two 32 GB cards was priced at
#: 28,107.9 MiB a rank (31,311.1 MiB with the margin) by the DERIVED process-rank row: a card with 30,949 MiB free
#: refused it, but an idle card (about 32,146 MiB free) would have admitted it, and one context of 305,412 columns ran
#: out of a whole 32 GB card at its second step. On eight cards the row asked 15,362.5 MiB a rank for ranks that held
#: 17.2 to 17.7 GB. The one-card door admitted the 79,052-column run below at 10,010.6 MiB and it held 16,806 MiB.
#: Priced from these runs (arwen_suite_curve_mib, ROUTE_RUN_MARGIN), one member alone on a card and a rank alone on its
#: card (arwen_shared_card_floor_bytes: the one-card price at its local columns) are asked what the runs held, as
#: rrfs_v2_dev's are.
ARWEN_RRFS_V2_TEMPO_RUN_PEAKS: tuple[RouteRunPeak, ...] = (
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=79_052, peak_mib=16_806.0,
        suite="rrfs_v2_tempo_candidate",
        receipt=("79,052 cells (an 8-card rank of the 610,089-cell globe), 200 steps, rc 0; peak at step 102, after the 30 min "
                 "radiation step; whole card 16,822 MiB; " + _RRFS_V2_TEMPO_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=157_560, peak_mib=22_086.0,
        suite="rrfs_v2_tempo_candidate",
        receipt=("157,560 cells (a 4-card rank of that globe), 200 steps, rc 0; peak at step 115, after the 30 min "
                 "radiation step; whole card 22,106 MiB; " + _RRFS_V2_TEMPO_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=230_005, peak_mib=28_196.0,
        suite="rrfs_v2_tempo_candidate",
        receipt=("230,005 cells, 200 steps, rc 0; peak at step 50; whole card 28,412 MiB; " + _RRFS_V2_TEMPO_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=305_412, peak_mib=31_384.0,
        suite="rrfs_v2_tempo_candidate", lower_bound=True,
        receipt=("305,412 cells (a 2-card rank of that globe): out of card memory at step 2 (t = 36 s) in the "
                 "monotonic scalar-transport pass, 'Out of memory allocating 1,410,994,688 bytes (allocated so far: "
                 "31,605,333,504 bytes)'; the process held 31,384 MiB, the whole card 32,130 MiB; "
                 + _RRFS_V2_TEMPO_RECEIPT)),
)
ARWEN_ROUTE_RUN_PEAKS = ARWEN_ROUTE_RUN_PEAKS + ARWEN_RRFS_V2_TEMPO_RUN_PEAKS

@dataclass(frozen=True)
class ArwenCardFit:
    """A shape that completed on one card: ``cells`` columns on the card (a rank's local columns, halo included, on
    several cards), ``levels`` levels, and ``free_mib`` the most the price may ask there: the free memory the door read
    on that card before the run, or the run's own largest whole-card peak.  A shape of the suite at the same levels
    with no more columns on a card is never priced above it: the completed run is the evidence, where the line through
    smaller runs reads higher."""

    suite: str
    cells: int
    levels: int
    free_mib: float
    receipt: str
    #: The completed run's own largest whole-card peak (MiB, from the receipt), where recorded: what the ask leaves
    #: over it beyond the margin is room an allocation that run did not hold may take (completed_shape_cap_mib).
    peak_mib: float | None = None


#: THE BREAKAGE IT PREVENTS (woof hex 0.7.0 with gfs_v17, 1 Dec 2026): priced at ROUTE_RUN_MARGIN over its own peak, a
#: shape that completed on a 32 GB card was refused on that card: 60 km at 55 levels with the binary32 state (31,732 MiB
#: asked, 31,642.6 MiB free; it ran there four times) and 120 km at 127 levels (32,028 MiB asked; it ran 24 h there).
#: The margin covers run-to-run spread where no run on such a card was made; where one completed, it is the evidence.
#: THE BREAKAGE THE 60 km BINARY32 VALUE PREVENTS (woof hex 0.7.0): that row took the free memory the door read before
#: the runs, 31,642.6 MiB, which is all the free memory an idle 32 GB card shows, rounded up; idle cards read a fraction
#: of a MiB under it and were refused "short by 0.0 MiB" (31,642.5 MiB free on one card, 31,642.6 shown on another), so
#: the shape never ran on the card class it was proven on. The row now takes the runs' largest whole-card peak instead.
ARWEN_CARD_FITS: tuple[ArwenCardFit, ...] = (
    # THE BREAKAGE THIS ROW ENDS (woof hex 0.7.5 to 0.7.7): 60 km with the binary32 state was refused on every 32 GB card.
    # A 6 h run of 0.7.5 from GFS 4 Dec 2026 00Z, sub-stepping its scalars (woof.hex.scalar_substep), had run out of card
    # memory there twice, at 12,240 s and 16,560 s (lease peak 31,940 MiB), so the earlier row was taken out. 0.7.8 ran that
    # same start for 24 h, and a second one, on such a card with nothing else on it. 31,600 MiB sits just under the
    # 31,642.6 MiB an idle card reads and 3,294 MiB over the larger peak: the card has to be the run's alone.
    ArwenCardFit(suite="gfs_v17:binary32", cells=163_842, levels=55, free_mib=31_600.0, peak_mib=28_306.0,
                 receipt=("x1.163842 60 km, 55 levels, binary32 state, fast numerics, 24 h at 360 s with hourly history, "
                          "sub-stepping from the first step, rc 0, 25 frames each, alone on one 32 GB card (32,607 MiB, "
                          "170 SM): GFS 4 Dec 2026 00Z held 28,262 MiB and GFS 11 Dec 2026 00Z 28,306 MiB (whole card, "
                          "every 0.5 s); woof hex 0.7.8, woof 3.0.15; 16 Dec 2026")),
    # NO ROW FOR 15 km ON SIX 96 GB CARDS. A row stood here from a 6 h run of 30 Nov (444,107 to 444,566 local columns a
    # rank, 94,739 to 96,650 MiB a card at its peak on cards of 97,887 MiB): that run was of an earlier tree. THE
    # BREAKAGE ITS REMOVAL PREVENTS: this release's own runs hold more a column (60 km on one card: 40,923 MiB at its
    # peak where that tree held 37,713; 30 km on two 96 GB cards: 327,681 local columns a rank, 83,213 MiB at its peak),
    # so the row admitted six cards with 100 MiB to spare for a run whose first steps would not fit. A row is the
    # evidence of a run of this code; without one the line through this release's runs prices the shape: six cards are
    # refused by name, eight (about 333,400 local columns a rank) are admitted, and the binary32 state has its own line.
    # THE BREAKAGE THIS ROW ENDS (a fresh install of 0.7.5 on a 24 GB card): 120 km with the binary32 state was priced
    # at 18,521.8 MiB free (the 16,838 MiB lease peak of 1 Dec on a 32 GB card, whose allocator keeps its pool while
    # the card has room, plus the margin), so a 24 GB card with about 2 GB held by anything else refused a run that
    # fits. The plain 6 h runs of 5 Dec held 11,734 to 11,920 MiB; the price stops at their largest plus the margin.
    ArwenCardFit(suite="gfs_v17:binary32", cells=40_962, levels=55, free_mib=13_112.0, peak_mib=11_920.0,
                 receipt=("x1.40962 120 km, 55 levels, binary32 state (GPUWM_FWD_SPEED=1), GFS 4 Dec 2026 00Z, 6 h at "
                          "720 s, rc 0: the lease's processes held 11,920 MiB on one 32 GB card (170 SM) and 11,736 and "
                          "11,734 MiB on one 24 GB card (128 SM), the last on this release's code; 13,112 MiB is the "
                          "largest plus ROUTE_RUN_MARGIN; 5 Dec 2026")),
    # THE BREAKAGE THIS ROW ENDS (woof hex 0.7.15 and earlier): under 120 km's 40,962 cells every mesh was priced as
    # 40,962 cells, so a 240 km globe with a 60 km region (13,194 cells) asked 13,112 MiB and a 10 or 12 GB card
    # refused it. The price now falls with the cells down to this run's.
    ArwenCardFit(suite="gfs_v17:binary32", cells=10_242, levels=55, free_mib=7_623.0, peak_mib=6_930.0,
                 receipt=("x1.10242 240 km, 55 levels, binary32 state, fast numerics, GFS 20 Dec 2026 12Z, 6 h, rc 0: the "
                          "forecast process held at most 6,930 MiB on one 24 GB card (128 SM; every 1 s); 7,623 MiB is "
                          "that plus ROUTE_RUN_MARGIN; woof hex 0.7.13; 21 Dec 2026")),
    # THE BREAKAGE THE 31,600 MiB VALUE PREVENTS (woof hex 0.7.7 on an idle RTX 5090, 12 Dec 2026): the row
    # took the free memory the door read before the 1 Dec run, 31,642.6 MiB, which is all an idle 32 GB card shows,
    # so the door refused the shape it proves on that card "short by 0.0 MiB" (the same fault the 60 km binary32
    # value had). 31,600 MiB sits under what an idle card reads and 2,484 MiB over the run's lease peak.
    ArwenCardFit(suite="gfs_v17", cells=40_962, levels=127, free_mib=31_600.0, peak_mib=29_116.0,
                 receipt=("x1.40962 120 km, --vertical-spec gfs-v17-l127, binary64 state, fast numerics, 24 h at 720 s "
                          "on one 32 GB card (the door read 31,642.6 MiB free of 32,149.8), rc 0, lease peak 29,116 "
                          "MiB; 1 Dec 2026")),
    ArwenCardFit(suite="gfs_v17:binary32", cells=655_362, levels=55, free_mib=87_997.0, peak_mib=79_997.0,
                 receipt=("x1.655362 30 km, 55 levels, gfs_v17:binary32 (GPUWM_FWD_SPEED=1 + budgeted fast transport "
                          "1536 MiB), 4 h at 180 s on one 96 GB card (96,691.6 MiB free), rc 0, 0 non-finite, "
                          "1 s nvidia-smi peak 79,997 MiB; free_mib retains full 10% ROUTE_RUN_MARGIN (87,997 MiB); "
                          "5 Dec 2026")),
    # THE BREAKAGE THIS ROW PREVENTS (rrfs_v2_tempo_candidate's own runs, 17 Dec 2026): past 157,560 columns the line
    # through its runs (arwen_column_level_line, the steepest chord) asks 32,491 MiB at 230,005 columns, more than an
    # idle 32 GB card has free (32,145.9 MiB), for a shape that completed on that card. 31,254 MiB is the run's
    # whole-card peak plus the full ROUTE_RUN_MARGIN; larger shapes keep the line (305,412 columns ran out of the card).
    ArwenCardFit(suite="rrfs_v2_tempo_candidate", cells=230_005, levels=55, free_mib=31_254.0, peak_mib=28_412.0,
                 receipt=("230,005 cells of a 48 km globe with a 3 km cap, 55 levels, --dt 18 with full-step LTS, 1 h, "
                          "fast numerics, rc 0, two history frames, alone on one 32 GB card (32,607 MiB, 170 SM): the "
                          "process held 28,196 MiB, the whole card 28,412 MiB (1 s samples); free_mib is that plus 10 %; "
                          "woof hex 0.7.10, woof 3.0.16; 17 Dec 2026")),
)


def arwen_card_fit(cells: int, levels: int, suite: str | None) -> ArwenCardFit | None:
    """The completed shape (:data:`ARWEN_CARD_FITS`) that bounds ``suite`` at ``cells`` columns a card and ``levels``:
    the same suite and levels, at least as many columns; the one asking least when several do."""

    fits = [fit for fit in ARWEN_CARD_FITS
            if fit.suite == suite and fit.levels == int(levels) and int(cells) <= fit.cells]
    return min(fits, key=lambda fit: fit.free_mib) if fits else None


def arwen_card_fit_words(levels: int, suite: str | None) -> str:
    """For a refusal: the largest shape of ``suite`` at ``levels`` that completed, and what a card held."""

    fits = [fit for fit in ARWEN_CARD_FITS if fit.suite == suite and fit.levels == int(levels)]
    if not fits:
        return ""
    fit = max(fits, key=lambda fit: fit.cells)
    return (f"; measured: {suite} at {fit.levels} levels completed with up to {fit.cells:,} columns a card in at "
            f"most {fit.free_mib:,.0f} MiB a card ({fit.receipt.split(':')[0]})")

#: A suite whose physics state an environment switch changes: ``suite -> (word, key, what)``.  With the word on (and
#: numerics not strict, which the engine requires for it) the run is priced from the rows under ``key``; a refusal of
#: the suite without it names the word and what the switch's runs need.  Data, not a code path per suite.
SUITE_STATE_SWITCHES: Mapping[str, tuple[str, str, str]] = MappingProxyType({
    "gfs_v17": ("WOOF_GFS_V17_FP32_POOL", "gfs_v17:binary32",
                "the GFS physics state in binary32, experimental, fast numerics only, values change"),
})


@dataclass(frozen=True)
class FastRouteMemoryRow:
    """What fast mode (``GPUWM_FWD_SPEED=1``) holds on a card against default numerics on the same run, measured.

    A run on one card is priced from ``runs``, the shapes measured on one card. A rank of a run on several cards, and
    a shape with no measured run, takes the line ``fixed_mib * (1 + margin) + factor * default_bytes``.
    """

    route: str
    suite: str
    configuration: str
    factor: float
    receipt: str
    #: The set of choices over the suite that the measured runs carried (None: the suite as it stands).
    profile: str | None = None
    fixed_mib: float = 0.0
    #: MiB of the fused boundary-layer column's work area in the measured peaks, on a card of ``area_processors``
    #: streaming multiprocessors: the area follows the card (mpasphys.rrfs.mynn_fast_v611.work_area_bytes).
    area_mib: float = 0.0
    area_processors: int = 188
    #: MiB the run holds less with small work areas beside half of ``area_mib``: the transport's smaller scratch, and
    #: what a card short of memory leaves in the pools (woof.hex.fast_memory.SMALL_WORK).
    small_mib: float = 0.0
    #: The highest use seen of each shape: CuPy's pools keep more on a card with more free, so a run on a larger card can
    #: hold more than the same run needs. The door adds ROUTE_RUN_MARGIN (10 %) to it.
    #: Measured one-card runs, smallest first: (cells, MiB held less the boundary-layer work area, MiB of that area for
    #: all of the cells at once). Between two runs a price lies on the line through them; below the first it is the
    #: first's; past the last it grows by ``per_cell_mib``. The card's processors take ``area_mib`` of the area at most.
    runs: tuple[tuple[int, float, float], ...] = ()
    #: The same with small work areas (:meth:`small`), measured with the card held to little more than the run needs.
    small_runs: tuple[tuple[int, float, float], ...] = ()
    #: The same with full work areas and the radiation's narrow batches (:meth:`narrow`), on a card with little more free.
    narrow_runs: tuple[tuple[int, float, float], ...] = ()
    runs_levels: int = 0
    per_cell_mib: float = 0.0
    work_areas: str = "full"

    def held_mib(self, cells: int, levels: int | None = None) -> float:
        """What a run of ``cells`` columns holds on one card, from the measured runs, without margin.

        THE BREAKAGE THIS PREVENTS (0.7.15's candidate): one line over default numerics' price, fitted to a 51,660- and
        a 552,920-cell region, asked for 21,132 MiB for a 59,327-cell region that held 18,152 and refused a
        ``convection_permitting`` region that held 12,196 on a card with 14,233 free."""
        count, first, last = int(cells), self.runs[0], self.runs[-1]
        if count <= first[0]:
            rest, area = first[1:]
        elif count >= last[0]:
            rest, area = last[1] + (count - last[0]) * self.per_cell_mib, last[2] * count / last[0]
        else:
            low, high = next(pair for pair in zip(self.runs, self.runs[1:]) if pair[0][0] <= count <= pair[1][0])
            share = (count - low[0]) / (high[0] - low[0])
            rest, area = (low[i] + (high[i] - low[i]) * share for i in (1, 2))
        deeper = max(1.0, int(levels or self.runs_levels) / self.runs_levels)
        return (rest + min(area, self.area_mib)) * deeper

    def record(self, cells: int | None = None, levels: int | None = None) -> dict[str, Any]:
        """How a price was made, for a receipt."""
        if self.runs and cells is not None:
            return {"priced_from": "measured runs", "held_mib": round(self.held_mib(cells, levels), 1),
                    "work_areas": self.work_areas}
        return {"priced_from": "default numerics", "factor": self.factor, "fixed_mib": self.fixed_mib,
                "work_areas": self.work_areas}

    def words(self, cells: int, levels: int) -> str:
        if self.runs:
            past = ("" if int(cells) <= self.runs[-1][0] else
                    f", an estimate past the largest measured run of {self.runs[-1][0]:,} columns")
            return (f"measured runs of the binary32 default: {self.held_mib(cells, levels):,.0f} MiB at {int(cells):,} "
                    f"columns of {int(levels)} levels{past} ({self.receipt})")
        return f"default numerics on this shape: {self.fixed_mib:.0f} MiB + {self.factor}x its price ({self.receipt})"

    def small(self) -> "FastRouteMemoryRow":
        """This row with small work areas."""
        return replace(self, fixed_mib=self.fixed_mib - self.area_mib / 2 - self.small_mib, area_mib=self.area_mib / 2,
                       small_mib=0.0, runs=self.small_runs or self.runs, work_areas="small")

    def narrow(self) -> "FastRouteMemoryRow":
        """This row with full work areas and radiation batches of 1,024 columns; itself where no such run was measured."""
        return replace(self, runs=self.narrow_runs, work_areas="full, narrow radiation") if self.narrow_runs else self

    def for_card(self, card: "CardProfile | None") -> "FastRouteMemoryRow":
        """This row on ``card``: its fixed part less the work area a card of fewer processors does not hold."""
        if card is None or self.area_mib <= 0.0:
            return self
        share = min(1.0, int(card.multiprocessors) / self.area_processors)
        return replace(self, fixed_mib=self.fixed_mib - self.area_mib * (1.0 - share), area_mib=self.area_mib * share,
                       area_processors=int(card.multiprocessors))


#: The profile word of a suite as it stands under ``--fullstep-local-timestep`` in its active mode: every rate class
#: keeps arrays and a halo of its own, which the fixed step's runs do not hold. A moving region always runs so.
RATE_CLASSES = "rate-classes"


#: Fast mode's card memory against default numerics, per route, suite and configuration. A shape of the MPAS suite
#: route with no row here is priced by FWD_SPEED_MEMORY_ELSEWHERE; the ArWen route's suites are priced from whole runs
#: in their own state (SUITE_STATE_SWITCHES, ARWEN_CARD_FITS). THE BREAKAGE IT PREVENTS (woof hex 0.7.3, 2026-12-03; 0.7.6, 2026-12-06):
#: one flat multiplier cannot price both small r300 (51.6k cells: 17,488-17,825 MiB fast vs 14,510 MiB default route
#: peak) and large r1100 (552,920 cells: 86,213 MiB fast vs 74,561 MiB default route peak) once the MYNN arena
#: (3600 MiB) and fast transport scratch (1536 MiB) are capped and CUDA graphs auto-skip above 250k cells.
#: Affine pricing ``1700 MiB + 1.135 * default_peak`` prices r300 at 18,165 MiB peak (19,981 MiB with 10% margin)
#: and r1100 (552,920 / 558,999 cells) at 86,327 / 87,154 MiB peak (94,960 / 95,869 MiB with full 10% margin).
FWD_SPEED_MEMORY_ROWS: tuple[FastRouteMemoryRow, ...] = (
    FastRouteMemoryRow(
        route="mpas", suite="hrrrv5", configuration="limited-area", factor=1.135, fixed_mib=1700.0, area_mib=3600.0,
        small_mib=2_540.0, runs_levels=59, per_cell_mib=0.136,
        runs=((10_739, 6_269.0, 803.0), (20_359, 8_195.0, 1_523.0), (31_251, 11_204.0, 2_338.0), (51_666, 15_298.0, 3_865.0),
              (120_470, 28_533.0, 9_012.0)),
        small_runs=((10_739, 5_051.0, 803.0), (59_327, 12_357.0, 4_438.0), (112_067, 21_130.0, 8_383.0), (120_470, 22_300.0, 9_012.0)),
        # THE BREAKAGE THIS LINE ENDS (0.7.15): a 1.25 km region of 108,724 cells took small work areas on a 32 GB card and
        # .183 s a step where full ones take .160 and hold 25,926 MiB there: the price of a full run was that of cards with
        # more free, 29,529 MiB.
        narrow_runs=((108_724, 22_671.0, 8_133.0),),
        receipt=("0.7.15, 59 levels, 3 km, the highest use of a run with memory to spare: 7,072 MiB at 10,740 cells, 9,718 at "
                 "20,359, 13,542 at 31,251 and 18,898 at 51,666 on a 96 GB card, 31,788 at 120,470 on a 32 GB card (18,152 "
                 "at 59,327 there); with small work areas 13,984 at 59,327 and 22,914 at 120,470, the card held to "
                 "14,800 and 22,000 MiB, the same bytes; with full ones and radiation batches of 1,024 columns 25,926 at "
                 "108,724 on a 32 GB card (1.25 km), free or held to 25,000 MiB, the same bytes")),
    FastRouteMemoryRow(
        route="mpas", suite="convection_permitting", configuration="limited-area", factor=1.135, fixed_mib=1700.0,
        small_mib=1_024.0, runs_levels=55, per_cell_mib=0.105,
        runs=((10_739, 5_116.0, 0.0), (20_359, 7_018.0, 0.0), (31_251, 11_102.0, 0.0), (59_327, 14_704.0, 0.0),
              (120_470, 21_952.0, 0.0)),
        small_runs=((10_739, 4_198.0, 0.0), (59_327, 9_002.0, 0.0), (120_470, 17_492.0, 0.0)),
        receipt=("0.7.15, 55 levels, 3 km, the highest use of a run with memory to spare: 5,116 MiB at 10,752 cells, 7,018 at "
                 "20,359, 11,102 at 31,254 and 14,704 at 59,334 on a 96 GB card, 21,952 at 120,470 on a 32 GB card (12,196 "
                 "at 59,327 there); with small work areas 4,198, 9,002 and 17,492, the card held to 10,000 MiB at "
                 "59,327 and to 21,000 at 120,470, the same bytes")),
    FastRouteMemoryRow(
        route="mpas", suite="convection_permitting", configuration="limited-area", factor=1.135, fixed_mib=1700.0,
        profile="hrrr-like-aerosol", small_mib=1_024.0, runs_levels=55, per_cell_mib=0.217,
        runs=((10_739, 5_698.0, 0.0), (31_251, 11_102.0, 0.0), (59_327, 15_386.0, 0.0)),
        small_runs=((10_739, 3_852.0, 0.0), (59_327, 9_634.0, 0.0)),
        receipt=("0.7.15, the plain 3 km region (aerosol-aware Thompson), one 32 GB card, 55 levels, 1 h: "
                 "4,830 MiB at 10,739 cells and 15,386 at 59,327, and 5,698 at 10,761 on a 96 GB card; at 31,251 cells the "
                 "11,102 of the suite without it; with small work areas and the card held to 6,000 and "
                 "11,500 MiB, 3,852 and 9,634, the same bytes. Past 59,327 cells it grows as it did from the first run "
                 "to the second")),
    FastRouteMemoryRow(
        route="mpas", suite="hrrrv5", configuration="global", factor=1.135, fixed_mib=1700.0, area_mib=3600.0,
        small_mib=1_024.0, runs_levels=59, per_cell_mib=0.136,
        runs=((40_962, 11_914.0, 3_064.0), (163_842, 26_989.0, 12_256.0)),
        small_runs=((40_962, 9_077.0, 3_064.0), (163_842, 24_867.0, 12_256.0)),
        receipt=("0.7.15, one 32 GB card, 59 levels, 1 h: 13,190 MiB at 40,962 cells (14,978 on a 96 GB card) and 30,244 at 163,842; with small "
                 "work areas 10,704 and 26,494, the card held to 11,000 and 26,000 MiB, the same bytes")),
    FastRouteMemoryRow(
        route="mpas", suite="hrrrv5", configuration="global", factor=1.135, fixed_mib=1700.0, area_mib=3600.0,
        profile=RATE_CLASSES, small_mib=1_024.0, runs_levels=59, per_cell_mib=0.2,
        runs=((35_778, 11_504.0, 2_676.0), (54_194, 14_688.0, 4_054.0), (111_362, 26_330.0, 8_330.0), (290_562, 61_924.0, 21_735.0)),
        small_runs=((35_778, 11_531.0, 2_676.0), (54_194, 14_353.0, 4_054.0), (111_362, 19_697.0, 8_330.0)),
        receipt=("0.7.15, --fullstep-lts-mode active, moving 3 km regions in a globe, 59 levels, one 96 GB card, the highest "
                 "use of a run with memory to spare: 14,180 MiB at 35,778 cells, 18,288 at 54,194, 29,930 at 111,362 and "
                 "65,524 at 290,562, and with small work areas 13,331, 16,153 and 21,497 at the first three, the card "
                 "held to the price before these runs")),
    FastRouteMemoryRow(
        route="mpas", suite="convection_permitting", configuration="global", factor=1.135, fixed_mib=1700.0,
        small_mib=1_024.0, runs_levels=55, per_cell_mib=0.105,
        runs=((40_962, 7_942.0, 0.0), (163_842, 22_430.0, 0.0)),
        small_runs=((40_962, 6_400.0, 0.0), (163_842, 18_732.0, 0.0)),
        receipt=("0.7.15, one 32 GB card, 55 levels, 1 h: 7,942 MiB at 40,962 cells and 21,956 at 163,842 (22,430 on a 96 GB card); with small work "
                 "areas 6,400 and 18,732, the card held to 9,200 and 18,000 MiB")),
    FastRouteMemoryRow(
        route="mpas", suite="mesoscale_reference", configuration="global", factor=1.135, fixed_mib=1700.0,
        small_mib=1_024.0, runs_levels=55, per_cell_mib=0.105,
        runs=((40_962, 9_154.0, 0.0), (163_842, 25_922.0, 0.0)),
        small_runs=((40_962, 7_536.0, 0.0), (163_842, 19_960.0, 0.0)),
        receipt=("0.7.15, one 32 GB card, 55 levels, 1 h: 8,584 MiB at 40,962 cells (9,154 on a 96 GB card) and 25,922 at 163,842; with small work "
                 "areas 7,536 and 19,960, the card held to 7,200 and 19,500 MiB, the same bytes")),
)


#: The fast-mode price of a suite or shape with no measured run on the MPAS suite route. THE BREAKAGE IT
#: PREVENTS (0.7.4 to 0.7.13): such a run under the switch was admitted at default numerics' price and could run out of
#: card memory part way. A measured row replaces it.
FWD_SPEED_MEMORY_ELSEWHERE = FastRouteMemoryRow(
    route="mpas", suite="*", configuration="*", factor=1.135, fixed_mib=1700.0,
    receipt="not measured on this shape: what fast mode adds to an hrrrv5 region")


#: A caller that knows the suite of a run and not what is laid over it: priced from the suite's largest measured runs.
ANY_PROFILE = "*"


def _held_most(row: FastRouteMemoryRow) -> float:
    return row.held_mib(60_000) if row.runs else 0.0


def fwd_speed_memory_factor(route: str, suite: str | None, configuration: str,
                            environ: Mapping[str, str] | None = None,
                            profile: str | None = ANY_PROFILE) -> tuple[float, FastRouteMemoryRow | None]:
    """(factor, row) for a run under ``GPUWM_FWD_SPEED=1``: the measured shape's (:data:`FWD_SPEED_MEMORY_ROWS`), else
    on the MPAS suite route :data:`FWD_SPEED_MEMORY_ELSEWHERE`; (1.0, None) with the switch off, whose price is
    default numerics', and on the WOOF-ArWen route. ``profile``: the set of choices over the suite (None: none), whose own
    measured runs price the run; without such runs it takes the suite's line.

    THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a plain 3 km region runs aerosol-aware Thompson, with three more
    tracers than ``convection_permitting`` alone. It held 15,386 MiB at 59,327 cells and was asked for 13,416."""

    import os
    env = os.environ if environ is None else environ
    if not _switch_on(env.get("GPUWM_FWD_SPEED")):
        return 1.0, None
    rows = [row for row in FWD_SPEED_MEMORY_ROWS
            if row.route == route and row.suite == suite and row.configuration == configuration]
    if not rows:
        found = FWD_SPEED_MEMORY_ELSEWHERE if route == "mpas" else None
    elif profile == ANY_PROFILE:
        # A caller that names nothing prices a plain run. THE BREAKAGE THIS PREVENTS (0.7.15's candidate): it took the
        # moving runs' row, and the 30 km hrrrv5 globe that runs on a 32 GB card was refused there.
        found = max((row for row in rows if row.profile != RATE_CLASSES), key=_held_most)
    else:
        found = next((row for row in rows if row.profile == profile), None) or replace(
            rows[0], profile=profile, runs=(), small_runs=(), narrow_runs=(), receipt=FWD_SPEED_MEMORY_ELSEWHERE.receipt)
    if found is None:
        return 1.0, None
    from .fast_memory import narrow_radiation, small_work
    return found.factor, (found.small() if small_work(env) else found.narrow() if narrow_radiation(env) else found)


def apply_fwd_speed_memory(base_bytes: int, fast_factor: float, fast_row: FastRouteMemoryRow | None,
                           *, run_margin: float | None = None, cells: int | None = None,
                           levels: int | None = None) -> int:
    """What the binary32 default asks where default numerics asks ``base_bytes``. ``cells`` (and ``levels``): one run
    alone on its card, priced from the row's measured runs where it has them; else the row's line."""
    if cells is not None and fast_row is not None and fast_row.runs:
        whole = 1.0 + (ROUTE_RUN_MARGIN if run_margin is None else float(run_margin))
        return int(math.ceil(fast_row.held_mib(cells, levels) * whole * float(1 << 20)))
    scaled = int(math.ceil(base_bytes * fast_factor)) if fast_factor != 1.0 else int(base_bytes)
    fixed_mib = 0.0 if fast_row is None else float(fast_row.fixed_mib)
    if fixed_mib == 0.0:
        return scaled
    # A fixed part below zero (a card with a smaller work area than the measured one) takes no margin off the price.
    margin = 0.0 if fixed_mib < 0.0 else ROUTE_RUN_MARGIN if run_margin is None else float(run_margin)
    return scaled + int(math.ceil(fixed_mib * (1.0 + margin) * float(1 << 20)))


def _switch_on(value: Any) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _switch_off(value: Any) -> bool:
    return str(value or "").strip().lower() in ("0", "false", "no", "off")


def admission_suite(suite: str | None, environ: Mapping[str, str] | None = None) -> str | None:
    """The key ``suite``'s measured runs are priced under in this process: the switch's key when its word is on and
    numerics are not strict (:data:`SUITE_STATE_SWITCHES`), else ``suite`` itself."""

    if suite is None or suite not in SUITE_STATE_SWITCHES:
        return suite
    import os

    env = os.environ if environ is None else environ
    word, key, _ = SUITE_STATE_SWITCHES[suite]
    strict = any(str(env.get(name, "")).strip().lower() == "strict" for name in ("WOOF_HEX_NUMERICS", "GPUWM_NUMERICS"))
    explicit_raw = env.get(word)
    on = _switch_on(explicit_raw) or (
        suite == "gfs_v17" and not _switch_off(explicit_raw) and _switch_on(env.get("GPUWM_FWD_SPEED"))
    )
    return key if on and not strict else suite


#: What the plain key of a suite with a state switch (:data:`SUITE_STATE_SWITCHES`) runs, for a plan's words.
SUITE_PLAIN_STATE_WORDS: Mapping[str, str] = MappingProxyType({
    "gfs_v17": "the GFS physics state in binary64",
})


def _numerics_word(value: Any) -> str:
    return str(value or "").strip().lower()


def planned_environment(suite: str | None, environ: Mapping[str, str] | None = None, *,
                        numerics: str | None = None) -> dict[str, str]:
    """A copy of this environment as the forecast door of ``suite``'s run will hold it: the numerics mode named and
    the suite's binary32 default applied (``turbo_controls.apply_fast_default``). ``numerics``: the mode the run will
    take (None: this process's, ``woof.hex.numerics``); strict numerics, or ``GPUWM_WRF_EXACT=1`` (an exact run, which
    needs strict), take no default. Nothing in this process's environment changes."""

    import os

    env = dict(os.environ if environ is None else environ)
    if numerics is None:
        from . import numerics as _numerics
        numerics = _numerics.mode()
    mode = "strict" if (_numerics_word(numerics) == "strict"
                        or str(env.get("GPUWM_WRF_EXACT", "") or "").strip() == "1") else "fast"
    env["WOOF_HEX_NUMERICS"] = env["GPUWM_NUMERICS"] = mode
    from .turbo_controls import apply_fast_default

    apply_fast_default(suite, env)
    return env


def planned_fast_memory(suite: str | None, configuration: str, *, numerics: str | None = None,
                        environ: Mapping[str, str] | None = None,
                        profile: str | None = ANY_PROFILE) -> tuple[float, FastRouteMemoryRow | None]:
    """:func:`fwd_speed_memory_factor` for an MPAS-route run that has not started, in the state it will take
    (:func:`planned_environment`): a plan asks what the forecast door will ask."""

    env = planned_environment(suite, environ, numerics=numerics)
    if _numerics_word(env["WOOF_HEX_NUMERICS"]) == "strict":
        return 1.0, None
    if suite is None:
        from .physics_default import default_suite
        suite = default_suite()
    return fwd_speed_memory_factor("mpas", suite, configuration, env, profile)


def planned_admission_suite(suite: str | None, environ: Mapping[str, str] | None = None, *,
                            numerics: str | None = None) -> str | None:
    """The key a run of ``suite`` that has not started yet is priced under at its forecast door: :func:`admission_suite`
    on this environment as the forecast door will hold it, after the suite's default state is applied to a copy
    (``turbo_controls.apply_fast_default``, which the forecast and global doors call before they price the
    card).  ``numerics``: the mode the run will take (None: this process's, ``woof.hex.numerics``); strict numerics, or
    ``GPUWM_WRF_EXACT=1`` (an exact run, which needs strict), keep the plain key.  Nothing in this process's
    environment changes.

    THE BREAKAGE IT PREVENTS (woof hex 0.7.11, a 60 km globe with a 30 km CONUS region, 184,939 cells, one RTX
    5090, 18 Dec 2026): ``mesh-plan --global-mesh --physics-suite gfs_v17`` priced the binary64 state (52,289.9 MiB
    required, "fits 3 cards"), the price of a run made with ``WOOF_HEX_GFS_V17_FAST_DEFAULT=0``, while the run it
    plans takes the binary32 state, the gfs_v17 default since 0.7.6: the door prices that state only after it has set
    the default in its own process, and the plan never did.  ``GPUWM_FWD_SPEED=1`` and ``WOOF_GFS_V17_FP32_POOL=1``
    did not move the plan's figure either.  The global door's own run of 60 km gfs_v17 on that card class asked
    31,600 MiB (``ADMISSION ... predicted=29,843.2 MiB margin=1,756.8 MiB``) where the plan asked 47,559."""

    if suite is None or suite not in SUITE_STATE_SWITCHES:
        return suite
    return admission_suite(suite, planned_environment(suite, environ, numerics=numerics))


def planned_state_words(suite: str | None, environ: Mapping[str, str] | None = None, *,
                        numerics: str | None = None) -> dict[str, Any] | None:
    """For a plan of ``suite``: the key it is priced under (:func:`planned_admission_suite`), the state that key runs,
    and the words that chose it; None for a suite with no state switch."""

    if suite is None or suite not in SUITE_STATE_SWITCHES:
        return None
    import os

    env = os.environ if environ is None else environ
    if numerics is None:
        from . import numerics as _numerics
        numerics = _numerics.mode()
    key = planned_admission_suite(suite, env, numerics=numerics)
    word, switched, what = SUITE_STATE_SWITCHES[suite]
    from .turbo_controls import GFS_V17_FAST_DEFAULT_MARK, gfs_v17_fast_default_held_off

    exact = str(env.get("GPUWM_WRF_EXACT", "") or "").strip() == "1"
    if key == switched:
        if _switch_on(env.get(word)):
            why = f"{word}=1"
        elif _switch_on(env.get("GPUWM_FWD_SPEED")):
            why = f"GPUWM_FWD_SPEED=1 (it sets {word}=1)"
        else:
            why = (f"the {suite} default since 0.7.6 ({GFS_V17_FAST_DEFAULT_MARK}=0 or --numerics strict prices "
                   f"{SUITE_PLAIN_STATE_WORDS.get(suite, 'the plain state')})")
        state = what.split(",")[0]
    else:
        if _numerics_word(numerics) == "strict" or exact:
            why = "GPUWM_WRF_EXACT=1 (exact numerics, strict)" if exact else "strict numerics"
        elif gfs_v17_fast_default_held_off(env):
            from .turbo_controls import FAST_DEFAULT_MARK
            why = f"{FAST_DEFAULT_MARK if _switch_off(env.get(FAST_DEFAULT_MARK)) else GFS_V17_FAST_DEFAULT_MARK}=0"
        elif _switch_off(env.get(word)):
            why = f"{word}=0"
        elif _switch_off(env.get("GPUWM_FWD_SPEED")):
            why = "GPUWM_FWD_SPEED=0"
        else:
            why = f"{word} off"
        state = SUITE_PLAIN_STATE_WORDS.get(suite, f"{suite} without {word}")
    return {"suite": suite, "priced_as": key, "state": state, "why": why,
            "numerics": "strict" if exact else _numerics_word(numerics) or "fast"}


def arwen_suite_switch_words(cells: int, levels: int, suite: str | None, run_margin: float | None = None) -> str:
    """For a refusal of ``suite`` priced without its state switch: the word and what its runs need free here; empty
    for a suite with no switch or no runs under it."""

    if suite is None or suite not in SUITE_STATE_SWITCHES:
        return ""
    word, key, what = SUITE_STATE_SWITCHES[suite]
    floor = arwen_suite_floor_bytes(int(cells), int(levels), key, run_margin)
    plain = arwen_suite_floor_bytes(int(cells), int(levels), suite, run_margin)
    if floor is None or (plain is not None and floor >= plain):
        return ""
    if suite == "gfs_v17":
        # GPUWM_FWD_SPEED=1 turns this switch on (admission_suite): the one word a user is told to set for speed.
        return (f"GPUWM_FWD_SPEED=1 (fast numerics; it sets {word}=1, {what}) is priced at {floor / MIB:,.0f} MiB "
                f"free for this run")
    return f"{word}=1 ({what}) is priced at {floor / MIB:,.0f} MiB free for this run"


#: Another physics route a refusal of ``suite`` names, as the words a user types (data, not a code path per suite).
#: THE BREAKAGE IT PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026): a plain global run from a GFS start on a 16 GB
#: card was refused for gfs_v17 with no word of the MPAS-A physics row the same door runs on that card.
SUITE_OTHER_ROUTES: Mapping[str, str] = MappingProxyType({
    "gfs_v17": "--physics-row mpas on the global door (MPAS-A's physics in place of gfs_v17, priced by its own runs)",
})


def arwen_shared_card_switch_words(local_cells: Sequence[int], levels: int, suite: str | None,
                                   run_margin: float | None = None, *, mesh_cells: int | None = None) -> str:
    """For a same-host refusal of ``suite`` priced without its state switch: the word and what the rank processes of
    this card (their local columns ``local_cells``; ``mesh_cells`` the whole mesh's, as
    :func:`arwen_shared_card_floor_bytes` takes it) need free under it; empty for a suite with no switch, with the
    switch already on, or where its runs ask no less.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.0, 1 Dec 2026): gfs_v17 at 15 km on six 96 GB cards is refused at 110,512
    MiB a card, and only the one-card door named WOOF_GFS_V17_FP32_POOL, under which the same six cards are priced
    61,910 MiB each: the several-card refusal sent the user for more cards and said nothing of the switch."""

    if suite is None or suite not in SUITE_STATE_SWITCHES or admission_suite(suite) != suite:
        return ""
    word, key, what = SUITE_STATE_SWITCHES[suite]
    cells = [int(n) for n in local_cells]
    floor = arwen_shared_card_floor_bytes(cells, int(levels), key, run_margin, mesh_cells=mesh_cells)
    plain = arwen_shared_card_floor_bytes(cells, int(levels), suite, run_margin, mesh_cells=mesh_cells)
    if floor is None or (plain is not None and floor >= plain):
        return ""
    return f"; {word}=1 ({what}) is priced at {floor / MIB:,.0f} MiB free on this card for the same ranks"


#: Whole-run peaks of SEVERAL rank processes of one tempo_edmf member on one card (``--samehost-devices 0,0``,
#: ``--samehost-ranks processes``) on the ArWen route: what a card holding them needs beyond the member alone.
#:
#: THE BREAKAGE IT PREVENTS (hex 0.7.0, 28 Nov 2026): the same-host gate priced each rank from the 55-level footprint
#: row, so two 127-level ranks with the drag on one card were admitted at 24,002 MiB plus margin and the second rank
#: ran out of card memory in the first step; a 127-level card without the drag was priced the same way, under the
#: 19,560 MiB the member holds alone on one card. :func:`arwen_shared_card_floor_bytes`.
ARWEN_SHARED_CARD_PEAKS: tuple[RouteRunPeak, ...] = (
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=40_962, peak_mib=18_338.0, suite="tempo_edmf", ranks=2,
        receipt=("two rank processes of x1.40962 120 km, 55 levels, on one card, the largest of eight runs, rc 0: 3 h "
                 "18,338 (res/rr-B), 1 h 17,835 five times (t120r2-B, -W2, tl120r2-B2, -T, -T2) and 16,559 and "
                 "16,527 (o-g-X, o-g-dampmulti); " + _ARWEN_120_RECEIPT)),
    RouteRunPeak(
        route="arwen", multiprocessors=170, levels=55, cells=40_962, peak_mib=23_251.0, suite="tempo_edmf", ranks=2,
        ngw=True,
        receipt=("two rank processes of x1.40962 120 km, 55 levels, on one card, 2 h, the default amplitude, rc 0 "
                 "(check c55-2r-on); "
                 + _ARWEN_NGW_RECEIPT)),
)

#: The retired 0.4.8 points, kept as the record (never priced).
RETIRED_MPAS_ROUTE_RUN_PEAKS_048: tuple[RouteRunPeak, ...] = (
    RouteRunPeak(
        route="mpas", multiprocessors=188, levels=55, cells=655_362, peak_mib=75_069.0,
        receipt=("x1.655362 30 km uniform globe, GEFS 2025-05-19 06Z members, 6 h, hex 0.4.8 MPAS physics "
                 "convection_permitting, dt 180 s, one member alone on an RTX PRO 6000 (97,887 MiB); the card's "
                 "nvidia-smi row sampled every 5 s over five member rounds, 2026-10-27")),
    RouteRunPeak(
        route="mpas", multiprocessors=170, levels=55, cells=40_962, peak_mib=12_664.0,
        receipt=("x1.40962 120 km uniform globe, GEFS 2025-05-19 06Z members 1-2, 1 h (6 steps of 600 s, radiation "
                 "at steps 0 and 3), hex 0.4.8 MPAS physics convection_permitting, fast numerics, one member per "
                 "group on an RTX 5090; the member processes' nvidia-smi compute-apps rows sampled every 1 s peaked "
                 "12,664 and 12,400 MiB (an earlier run of member 1 alone peaked 10,940 MiB), 2026-10-27")),
)
#: Uniform quasi-uniform globes only (the rows the global ensemble door runs).  Variable-resolution and multi-zoom
#: globes are priced by their own whole runs in ``card_fit``; a 3-zone multi-zoom globe of 143,420 cells peaked
#: 26,800 MiB on the MPAS route, above this line, so this curve is not their price.

#: Headroom over the MPAS-route whole-run curve, the same 10 % the card-fit whole-run curve carries
#: (``card_fit.WHOLE_RUN_MARGIN``): the curve passes through sampled peaks a sampler can miss by a spike.
ROUTE_RUN_MARGIN = 0.10


@dataclass(frozen=True)
class MpasMemberRow:
    """Co-resident MPAS-suite members of one mesh on one card, measured: the card's peak at 1 and at N members."""

    levels: int
    cells: int
    solo_peak_mib: float
    peaks_mib: tuple[tuple[int, float], ...]   # (members, whole-card peak MiB), N >= 2
    receipt: str
    #: The physics suite and mesh kind the row was measured on; None = any.  A row that names them prices only runs
    #: of that suite on that kind of mesh, and is preferred there over the rows that name none (the suite's own
    #: measurement, as :func:`route_peak_rows` prefers a suite's own whole runs).
    suite: str | None = None
    mesh_kind: str | None = None
    #: The physics route the members ran on: ``"mpas"`` (one process per member, ``multi_member.admit_suite_group``)
    #: or ``"arwen"`` (resident members in one process, ``multi_member._run_members``).
    route: str = "mpas"

    def increment_mib(self) -> float:
        """The largest measured cost of each member after the first."""
        return max((peak - self.solo_peak_mib) / (members - 1) for members, peak in self.peaks_mib)


#: A regional hrrrv5 member (3 km cull, 59 levels, the RRFS producer's grid): THE BREAKAGE IT PREVENTS (REFS member
#: ensemble scout, 2026-12-07): no row covered 59 levels, so a ``forecast --members`` roster of three 30,120-cell
#: members was charged three whole solo floors (11.22 GB each) and refused on a 32 GB RTX 5090 by 648 MB, while two
#: members peaked 16,270 MiB.
MPAS_REGIONAL_HRRRV5_ROW = MpasMemberRow(
    levels=59, cells=30_120, solo_peak_mib=8_520.0, peaks_mib=((2, 16_270.0), (3, 24_416.0)),
    suite="hrrrv5", mesh_kind="point-cull",
    receipt=("3 km regional cull q3.96.30120 (r220 km, 96 km background), 59 levels, hrrrv5 MPAS route, RRFS start "
             "2026-12-06T00, fast numerics, RTX 5090 32 GB (shared card pool); 1 member: pool peaks 8,520 / 8,518 / 8,516 MiB "
             "(three runs); 2 co-resident members (forecast --members, SPPT+SKEB on): 16,270 MiB (per-process sampler, "
             "pool 16,076); 2026-12-07; 3 co-resident members (regional --members, group g01 "
             "gep01, gep02, rrfs, GEFS and RRFS starts 2026-12-07T00, 6 h, SPPT+SKEB on): pool lease peak 24,008 MiB, "
             "404 s; the REFS case, 14 members in 5 groups of 3,3,3,3,2 (REFS m001-m005, "
             "rrfs, hrrr, each at 00Z and 18Z+6 h): pool lease peak 24,416 MiB, held 1,667 s; ae2c4985, 2026-12-07"))

#: A regional ArWen-route member (3 km cull, 55 levels, resident members of one ``forecast --members`` roster):
#: THE BREAKAGE IT PREVENTS (REFS member ensemble, 2026-12-07): no ArWen row existed, so every resident member was
#: charged a whole solo floor (11,899 MiB on this cull) and the door ran one member per card.  Measured once resident
#: members could run at all (the roster keeps its local-memory store, and the Grell-Freitas workspace is per member:
#: woof.hex.multi_member.pin_local_memory_store, samehost_physics_scope_v841 ``gf_lanes``).  ``suite`` is None because
#: the ArWen roster admission does not name one; measured on arwen_mpas_column.
MPAS_REGIONAL_ARWEN_ROW = MpasMemberRow(
    levels=55, cells=30_120, solo_peak_mib=10_016.0, peaks_mib=((2, 17_386.0), (3, 25_260.0)),
    mesh_kind="point-cull", route="arwen",
    receipt=("3 km regional cull q3.96.30120 (r220 km, 96 km background), 55 levels, arwen_mpas_column (WOOF-ArWen route, "
             "cu_grell_freitas), REFS m001/m002 starts 2026-12-07T00 with their own boundaries, SPPT+SKEB on, 1 h, "
             "RTX 5090 32 GB (shared card pool), per-process nvidia-smi samples every 1 s: 1 member 10,016 MiB (m001) and "
             "9,762 MiB (m002); 2 resident members 17,386 MiB; 2026-12-07; the "
             "REFS case, 6 h, 14 members (regional --members all,rrfs,hrrr --lagged 0,6 --members-per-card 3, 9c40f15b): "
             "3 resident members 24,882 / 25,260 / 24,752 MiB, 2 resident 17,386 MiB, pool lease peak 25,758 MiB"))

#: THE BREAKAGE IT PREVENTS (both-routes matrix RED 2, hex 0.4.14, 2026-11-06): ``multi_member.admit_suite_group``
#: charged every co-resident MPAS member the whole one-member price (17.97 GB at 120 km on an RTX PRO 6000), so
#: 2 members asked 36.08 GB and were refused on any card with less free, while 2 members peaked at 10.8 GB.  Each
#: member after the first is now charged the measured increment (+ROUTE_RUN_MARGIN) on meshes no larger than the
#: measured one; larger meshes keep the full per-member price until a row there is measured.
MPAS_MEMBER_ROWS: tuple[MpasMemberRow, ...] = (
    MpasMemberRow(
        levels=55, cells=40_962, solo_peak_mib=9_162.0, peaks_mib=((2, 10_780.0), (4, 21_872.0)),
        receipt=("x1.40962 120 km global-120km row, GFS 2023-03-31 12Z, MPAS convection_permitting, fast numerics, 1 h, "
                 "SPPT on, RTX PRO 6000 (188 SM); whole-card nvidia-smi rows of every member process every 0.5 s: "
                 "1 member 9,162 MiB, 2 co-resident members 10,780 MiB, 4 members 21,872 MiB; hex 0.4.14 release "
                 "measurement, 2026-11-06")),
    MpasMemberRow(
        levels=55, cells=163_842, solo_peak_mib=18_136.0, peaks_mib=((2, 29_502.0), (4, 56804.0)),
        receipt=("x1.163842 60 km global-60km row, GFS 2023-03-31 12Z, MPAS convection_permitting, fast numerics, 1 h, "
                 "SPPT on, RTX PRO 6000 (188 SM); whole-card nvidia-smi rows every 0.5 s: 1 member 18,136 MiB, "
                 "2 co-resident members 29,502 MiB, 4 members 56,804 MiB; hex 0.4.14 release measurement, "
                 "2026-11-06")),
    MPAS_REGIONAL_HRRRV5_ROW,
    MPAS_REGIONAL_ARWEN_ROW,
)


def mpas_member_increment_bytes(cells: int, levels: int, *, suite: str | None = None,
                                mesh_kind: str | None = None, route: str = "mpas") -> int | None:
    """Bytes each co-resident MPAS member after the first is charged, or None where no row covers the mesh.

    ``suite`` and ``mesh_kind`` (``"global"``, ``"point-cull"``): a row measured on that suite and kind of mesh
    covers only such runs and is preferred over the general rows; callers that name neither read the general rows
    only, as before.  ``route``: the rows measured on that physics route only (``"mpas"`` unless named)."""

    rows = [row for row in MPAS_MEMBER_ROWS if int(cells) <= row.cells and int(levels) <= row.levels
            and row.suite in (None, suite) and row.mesh_kind in (None, mesh_kind) and row.route == route]
    own = [row for row in rows if row.suite is not None or row.mesh_kind is not None]
    rows = own or rows
    if not rows:
        return None
    row = min(rows, key=lambda r: r.cells)   # the smallest measured mesh that covers this one
    return int(round(row.increment_mib() * (1.0 + ROUTE_RUN_MARGIN) * MIB))


def mpas_rank_card_bytes(local_cells: int, levels: int, model: "ShapedFootprintModel | None" = None,
                         margin_bytes: int | None = None, *, suite: str | None = None,
                         owned_cells: int | None = None) -> int:
    """Bytes a card needs free for ONE rank of a member split one rank per card (MPAS route).

    The rank ledger's required bytes (:mod:`woof.hex.mpasphys.rank_ledger`: named array groups, measured per owned
    and per local column on ranks of 131,921 to 664,285 columns), plus a run's own ``--headroom-mib``
    (``margin_bytes``).  ``owned_cells``: the rank's own columns where the partition is known (the door passes the
    real layout's); unknown, every local column is counted as owned.

    THE BREAKAGE IT PREVENTS (8 x RTX PRO 6000, woof hex 0.6.2, 2026-11-25).  The price was a curve through whole
    members on one card and one failed rank, times a rank ratio, times a margin.  A 2-card rank of the 15 km globe
    was refused at 487,536,348,137 bytes (the whole mesh on one card: 265,911,841,909), and under 655,362 columns
    the same curve was up to 14 GiB under what the cards held (24 km on 2, 4 and 8 cards, 13 km on 6 and 8).  The
    two-card rows of 2026-11-06 (120 and 60 km) and the hrrrv5 30 km splits of 2026-11-09 are rows of the ledger.

    ``model`` is not read: the ledger's per-card terms were measured on 188 SM cards and are not rescaled."""

    from .mpasphys.rank_ledger import rank_card_bytes

    return (rank_card_bytes(int(local_cells), int(levels), suite=suite, owned_cells=owned_cells)
            + (0 if margin_bytes is None else int(margin_bytes)))


def _peak_card_mib(peak: "RouteRunPeak") -> float:
    """The memory of the card class a measured run was made on (its multiprocessor count, one known card), else
    infinite: a run on an unknown class supersedes nothing."""
    keys = [key for key, card in KNOWN_CARDS.items() if int(card.multiprocessors) == int(peak.multiprocessors)]
    if len(keys) != 1:
        return math.inf
    from .mesh_point import CARD_ALIASES

    return next((float(nameplate) for key, _generator, nameplate in CARD_ALIASES.values() if key == keys[0]),
                math.inf)


def superseded_floors(rows: Sequence["RouteRunPeak"]) -> tuple["RouteRunPeak", ...]:
    """The out-of-memory floors (``lower_bound``) among ``rows`` that a completed run contradicts: the same suite,
    drag and rank count, at no fewer columns times levels, on a card with no more memory, holding less than the
    floor.  The two cannot both describe the code that prices: the floor is of a build since fixed.  The rule
    ``card_fit.one_card_peak`` applies to the plan's own rows.

    THE BREAKAGE IT PREVENTS (woof hex 0.7.12 plan check, 18 Dec 2026): the 0.7.5 floor of 31,940 MiB at 60 km on a
    32 GB card (binary32, scalar sub-steps, out of memory twice) stayed a point of the gfs_v17:binary32 curve after
    0.7.8 completed that start for 24 h on that card class holding 28,306 MiB.  The completed shape capped the ask at
    31,600 MiB up to 163,842 cells, and one column more read the floor: 35,163.7 MiB at 164,118 cells, 3,564 MiB more
    for 276 columns, in the forecast door and the plan alike."""
    done = [peak for peak in rows if not peak.lower_bound]
    return tuple(row for row in rows if row.lower_bound and any(
        peak.suite == row.suite and peak.ngw == row.ngw and peak.ranks == row.ranks
        and int(peak.cells) * int(peak.levels) >= int(row.cells) * int(row.levels)
        and _peak_card_mib(peak) <= _peak_card_mib(row) and float(peak.peak_mib) < float(row.peak_mib)
        for peak in done))


def route_peak_rows(route: str = "mpas", suite: str | None = None, *,
                    keep_superseded: bool = False) -> tuple["RouteRunPeak", ...]:
    """The measured whole runs that price one ``route`` member of ``suite``: the suite's own rows when it has any,
    otherwise the route's general rows (data, never a code path per suite name); an out-of-memory floor a completed
    run superseded (:func:`superseded_floors`) is not one of them, unless ``keep_superseded``."""

    # The ArWen runs with the drag on price only a run with it on (arwen_suite_curve_mib).
    rows = MPAS_ROUTE_RUN_PEAKS if route == "mpas" else tuple(peak for peak in ARWEN_ROUTE_RUN_PEAKS if not peak.ngw)
    own = tuple(peak for peak in rows if suite is not None and peak.suite == suite)
    chosen = own or tuple(peak for peak in rows if peak.suite is None)
    gone = () if keep_superseded else superseded_floors(chosen)
    return tuple(peak for peak in chosen if peak not in gone)


def route_run_curve_mib(cells: int, route: str = "mpas", levels: int = MODEL_VERTICAL_LEVELS,
                        suite: str | None = None, *, keep_superseded: bool = False) -> float | None:
    """Peak MiB of one ``route`` member on ``cells`` columns, from that route's measured whole runs, or None.

    ``suite``: a physics suite with measured runs of its own is read from those (:func:`route_peak_rows`).

    Straight between neighbouring measured runs (peaks made non-decreasing in cells), the end segments' slopes
    past the smallest and the steepest chord into the largest past it; one run alone scales cell-linear.
    One member alone on one card only: a rank of a split member is priced by the rank ledger.  The runs were measured on different cards;
    the per-card terms (CUDA local-memory store, radiation chunk) differ between them by a few hundred MiB, far
    inside :data:`ROUTE_RUN_MARGIN`.  Derived between and past the measured sizes, not measured there."""

    points: dict[int, float] = {}
    for peak in route_peak_rows(route, suite, keep_superseded=keep_superseded):
        if peak.levels == int(levels):
            points[peak.cells] = max(points.get(peak.cells, 0.0), float(peak.peak_mib))
    if not points:
        return None
    xs = sorted(points)
    ys: list[float] = []
    for x in xs:
        ys.append(max([points[x], *ys[-1:]]))
    x = float(cells)
    if len(xs) == 1:
        return ys[0] * x / xs[0]
    if x > xs[-1]:
        # Past the largest run: the steepest of the last segment and the chords into the largest run from the runs
        # with at most three quarters of its cells.  THE BREAKAGE IT PREVENTS (2026-11-15): two runs a few per cent
        # apart (654,432 and 700,362 cells, whose peaks differ by run-to-run spread as much as by size) make a last
        # segment of 0.028 MiB a cell, a third of the 0.083 the route holds between 60 and 29 km, and would admit a
        # 22 km globe on a 96 GB card it cannot fit.  Where the runs are spread out this is the last segment.
        slope = max([(ys[-1] - ys[-2]) / (xs[-1] - xs[-2]),
                     *((ys[-1] - y) / (xs[-1] - xi) for xi, y in zip(xs, ys) if xi <= 0.75 * xs[-1])])
        return max(0.0, ys[-1] + slope * (x - xs[-1]))
    segment = next((i for i in range(1, len(xs)) if x <= xs[i]), len(xs) - 1)
    x0, x1, y0, y1 = xs[segment - 1], xs[segment], ys[segment - 1], ys[segment]
    return max(0.0, y0 + (y1 - y0) * (x - x0) / (x1 - x0))


def model_for_run(card: CardProfile, configuration: str = 'global', levels: int = MODEL_VERTICAL_LEVELS,
                  *, route: str = 'arwen', suite: str | None = None,
                  rollback_armed: bool = False, cells: int | None = None,
                  qualified_defaults: bool = True) -> ShapedFootprintModel:
    """Use the measured allocation policy for this route, with the legacy fallback."""
    from .compact_memory import compact_model
    return ((compact_model(card, configuration, levels, route=route, suite=suite,
                          rollback_armed=rollback_armed, cells=cells, whole_run=False) if qualified_defaults else None)
            or model_for_card(card, configuration, levels, rollback_armed=rollback_armed))


def _curve_at_levels(cells: int, route: str, levels: int, suite: str | None) -> float | None:
    """:func:`route_run_curve_mib` on ``levels``; where no run was measured on that vertical grid, the curve of the
    measured grid (55 levels where there is one) with extra levels scaled up: a different vertical grid still pays
    for that route's physics."""

    curve = route_run_curve_mib(cells, route, levels, suite)
    if curve is None:
        measured = sorted({peak.levels for peak in route_peak_rows(route, suite)})
        reference = MODEL_VERTICAL_LEVELS if MODEL_VERTICAL_LEVELS in measured else (measured[0] if measured else None)
        curve = None if reference is None else route_run_curve_mib(cells, route, reference, suite)
        if curve is not None:
            curve *= max(1.0, levels / reference)
    return curve


def route_required_free_bytes(cells: int, model: ShapedFootprintModel | None = None,
                              margin_bytes: int | None = None, *, route: str = "arwen",
                              suite: str | None = None, run_margin: float | None = None) -> int:
    """:func:`required_free_bytes` for one member on ``route``.

    ``run_margin`` replaces :data:`ROUTE_RUN_MARGIN` on the MPAS route's measured curve (the door's explicit
    ``--memory-margin``); None keeps the default.

    The WOOF-ArWen route is exactly :func:`required_free_bytes`.  The MPAS route is never below it, and never below
    its own measured whole-run curve (:func:`route_run_curve_mib`) plus :data:`ROUTE_RUN_MARGIN` plus the
    model's margin.  The co-tenancy price both the ensemble planner and the roster admission charge per member
    (U-H4, :data:`MPAS_ROUTE_RUN_PEAKS`).  ``suite`` names the run's physics suite: one with measured whole runs
    of its own (hrrrv5) is priced from them, every other from the route's general curve."""

    if route not in PHYSICS_ROUTES:
        raise ValueError(f"physics route {route!r} is not one of {PHYSICS_ROUTES}")
    model = FOOTPRINT_MODEL if model is None else model
    from .compact_memory import CompactFootprintModel
    if route == "mpas" and isinstance(model, CompactFootprintModel) and model.route == route:
        return model.required_with_run_margin(cells, margin_bytes, run_margin)
    base = required_free_bytes(cells, model, margin_bytes)
    if route == "arwen":
        # A suite with measured one-card runs of its own on this route is never priced under them
        # (ARWEN_ROUTE_RUN_PEAKS); every other ArWen suite is exactly required_free_bytes, as before.
        floor = arwen_suite_floor_bytes(int(cells), int(getattr(model, "levels", MODEL_VERTICAL_LEVELS)), suite,
                                        run_margin)
        return base if floor is None else max(base, floor + (0 if margin_bytes is None else int(margin_bytes)))
    curve = _curve_at_levels(int(cells), route, int(model.levels), None)
    if curve is None:
        raise ValueError(f"no whole-run memory measurement for physics route {route}")
    own = [peak for peak in (MPAS_ROUTE_RUN_PEAKS if route == "mpas" else ())
           if suite is not None and peak.suite == suite]
    if own:
        # The suite's own runs only ever raise the price, and only where they were measured: inside and above their
        # sizes the suite curve; below the smallest one that run scaled by cells (an extrapolated intercept would
        # raise every small mesh with no measurement behind it).
        smallest = min(own, key=lambda peak: peak.cells)
        if int(cells) >= smallest.cells:
            measured = _curve_at_levels(int(cells), route, int(model.levels), suite)
        else:
            measured = (smallest.peak_mib * int(cells) / smallest.cells
                        * max(1.0, int(model.levels) / smallest.levels))
        curve = max(curve, measured)
    # The curve is whole-card nvidia-smi peaks of complete runs: they already hold the radiation arena and the
    # instrument gap the footprint model's margin terms price, so the curve is charged its ROUTE_RUN_MARGIN only (a
    # run's own --headroom-mib still adds).  THE BREAKAGE IT PREVENTS (hex 0.4.14, 2026-11-06): adding the
    # 3.2 GB model margin on top of the margin-carrying curve priced a 9.2 GB 120 km member at 17.97e9 bytes.
    margin = 0 if margin_bytes is None else int(margin_bytes)
    fraction = ROUTE_RUN_MARGIN if run_margin is None else float(run_margin)
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"a memory margin is a fraction of the run's peak from 0 to under 1, got {fraction!r}")
    return max(base, int(round(curve * (1.0 + fraction) * MIB)) + margin)


def _run_margin_fraction(run_margin: float | None) -> float:
    fraction = ROUTE_RUN_MARGIN if run_margin is None else float(run_margin)
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"a memory margin is a fraction of the run's peak from 0 to under 1, got {fraction!r}")
    return fraction


def arwen_column_level_line(suite: str | None) -> tuple[float, float] | None:
    """``(fixed MiB, MiB per column per level)`` of the line ``fixed + slope * levels * columns`` that lies on or above
    every completed one-card run of ``suite`` on the WOOF-ArWen route with the drag off (:data:`ARWEN_ROUTE_RUN_PEAKS`), or
    None with fewer than two such runs far enough apart.

    THE CAUSE IT PRICES (hex 0.7.0, 28 Nov 2026).  What a tempo_edmf run holds is a part that does not scale with
    the mesh (the CUDA context and local-memory store, the radiation chunk's workspace, kernel images and pool blocks)
    and a part per column per level (the column state and scratch).  Priced from one mesh size per level count
    scaled through zero columns, 120 km lost most of the first part, and the 60 km L127 floor (a run that ran out of
    memory) carried to 48 or 96 GB cards no level term at all.  The slope is the steepest chord between two completed
    runs whose column-level products differ by at least a quarter (closer pairs measure run-to-run spread, not size);
    ``fixed`` is the largest remainder, so no completed run lies above the line.  Derived between and past the
    measured shapes, not measured there."""

    if suite is None:
        return None
    points = [(float(peak.levels) * float(peak.cells), float(peak.peak_mib)) for peak in ARWEN_ROUTE_RUN_PEAKS
              if peak.suite == suite and not peak.ngw and not peak.lower_bound and peak.ranks == 1]
    slopes = [(y1 - y0) / (x1 - x0) for x0, y0 in points for x1, y1 in points if x1 > x0 and x1 - x0 >= 0.25 * x1]
    if not slopes:
        return None
    slope = max(0.0, max(slopes))
    return max(y - slope * x for x, y in points), slope


def arwen_suite_curve_mib(cells: int, levels: int, suite: str | None, *, ngw: bool = False) -> float | None:
    """Peak MiB of ONE ``suite`` member alone on one card on the WOOF-ArWen route, from the suite's measured runs; None for
    a suite with none (its price is the footprint row alone).

    Drag off, the largest of: the column-level line through every completed run (:func:`arwen_column_level_line`);
    the measured curve at each measured level count up to ``levels`` (:func:`route_run_curve_mib` through that level
    count's runs, a failed run's floor included), so more levels never cost less; and past the largest measured
    level count, its curve scaled up by levels.  A level count between measured ones is priced by the line and the
    level counts below it, no longer by the 55-level curve scaled by levels (which put 126 levels over 127).  Drag on
    (``ngw``): the runs with the drag on at ``levels``, each carried to ``cells`` along the line's slope at
    ``levels``; None where no run with the drag was measured at that level count."""

    if suite is None or not any(peak.suite == suite for peak in ARWEN_ROUTE_RUN_PEAKS):
        return None
    line = arwen_column_level_line(suite)
    if not ngw:
        measured = sorted({peak.levels for peak in route_peak_rows("arwen", suite)})
        curves = [0.0 if line is None else line[0] + line[1] * int(levels) * int(cells)]
        curves += [route_run_curve_mib(int(cells), "arwen", count, suite) or 0.0
                   for count in measured if count <= int(levels)]
        if measured and int(levels) > measured[-1]:
            # Scaled to a level count no run of this key measured, a superseded floor still stands: the runs that
            # superseded it were made at its own level count.  THE BREAKAGE IT PREVENTS (0.7.12, the price-cliff
            # fold): dropping the 0.7.5 60 km floor here moved gfs_v17:binary32 at 127 levels and 60 km from 81,128
            # to 73,271 MiB, under 2 % over the 71,883 MiB a 2 h run of the tree before the 0.7.0 fold held there
            # (ARWEN_GFS_V17_RUN_PEAKS, the 120 km binary32 row), where a 24 h run holds more.
            curves.append((route_run_curve_mib(int(cells), "arwen", measured[-1], suite, keep_superseded=True)
                           or 0.0) * int(levels) / measured[-1])
        if not measured or int(levels) < measured[0]:
            curves.append(_curve_at_levels(int(cells), "arwen", int(levels), suite) or 0.0)
        return max(curves)
    rows = [peak for peak in ARWEN_ROUTE_RUN_PEAKS
            if peak.suite == suite and peak.ngw and peak.ranks == 1 and peak.levels == int(levels)]
    if not rows:
        return None
    per_column = 0.0 if line is None else line[1] * int(levels)
    return max(max(0.0, float(peak.peak_mib) + per_column * (int(cells) - peak.cells)) for peak in rows)


@dataclass(frozen=True)
class StrictRadiationRow:
    """What strict numerics add to ONE process of ``suite`` on the WOOF-ArWen route over the default numerics its measured
    whole runs (:data:`ARWEN_ROUTE_RUN_PEAKS`) were made with: the radiation image built in binary64 in place of
    binary32.  Two parts, each measured: the per-thread local frame of the widest radiation kernel, binary64 against
    binary32, at two level counts (the CUDA local-memory store is ``(frame - 1,024 B)`` times the card's resident
    threads, so the store grows by the frame difference times those threads); and one radiation call's device
    high-water over its inputs, binary64 against binary32, at several column counts and the two level counts: a fixed
    part (the call's chunk scratch, ``chunk_columns`` wide) and a part per column per level, for at most
    ``block_columns`` columns (the seam calls the radiation on blocks of that many)."""

    suite: str
    levels: tuple[int, int]
    frame_delta_bytes: tuple[int, int]
    chunk_columns: int
    block_columns: int
    scratch_bytes_per_chunk_column_level: float
    bytes_per_column_level: float
    receipt: str

    def frame_delta(self, levels: int) -> float:
        (l0, l1), (f0, f1) = self.levels, self.frame_delta_bytes
        return max(0.0, f0 + (f1 - f0) * (int(levels) - l0) / (l1 - l0))

    def extra_bytes(self, cells: int, levels: int, resident_threads: int) -> int:
        columns = min(int(cells), int(self.block_columns))
        scratch = self.scratch_bytes_per_chunk_column_level * min(int(self.chunk_columns), columns) * (int(levels) + 1)
        arena = self.bytes_per_column_level * columns * int(levels)
        return int(round(self.frame_delta(levels) * int(resident_threads) + scratch + arena))


#: THE BREAKAGE IT PREVENTS (woof hex 0.7.7, found by the gpuwm 3.0.15 pre-flight frame census, 12 Dec 2026): a
#: gfs_v17 run under ``--numerics strict`` builds the GFS v17 radiation in binary64 (woof's gfs_v17 host: "double"
#: when strict, "single" otherwise), whose shortwave kernel carries a 16,784 B local frame at 127 levels against the
#: 13,664 B of the binary32 image, and whose call holds every column array at twice the width.  Every 127-level gfs_v17
#: run the price reads was made with default numerics, so at 120 km and 127 levels the door asked 31,643 MiB of an
#: RTX 5090 (32,149 MiB free) for a strict run that needs about 3.5 GiB more than the default run's 29,116 MiB: it said
#: "fits" for a run that cannot fit.  Measured on an RTX 5070 Ti (70 SM, 1,536 threads per SM), gpuwm 3.0.14, one
#: GfsRadiation.run per process as the seam calls it (chunk 4096): frames 16,784 / 13,664 B at 127 levels and 7,568 /
#: 6,176 B at 55 (the store read 1,616 against 1,298 MiB and 670 against 530 MiB, the frame law to the MiB); the call's
#: high-water over its inputs, binary64 less binary32, 2,012.8 / 2,781.0 / 3,681.5 MiB at 20,000 / 40,962 / 65,536
#: columns and 127 levels and 1,217.2 / 1,611.5 MiB at 40,962 / 65,536 columns and 55 levels: 1,280 and 560 MiB of
#: chunk scratch (5 arrays of (levels + 1) x 128 g-points x 4096 columns x 4 B) plus 302.6 and 305.9 B a column a
#: level, the larger kept.
STRICT_RADIATION_ROWS: tuple[StrictRadiationRow, ...] = (
    StrictRadiationRow(
        suite="gfs_v17", levels=(55, 127), frame_delta_bytes=(7_568 - 6_176, 16_784 - 13_664), chunk_columns=4_096,
        block_columns=65_536, scratch_bytes_per_chunk_column_level=5 * 128 * 4, bytes_per_column_level=305.9,
        receipt=("GfsRadiation.run, binary64 against binary32, woof 3.0.14, RTX 5070 Ti (70 SM), 12 Dec 2026; "
                 "one process per precision and column count, the seam's chunk 4096")),
)


def strict_numerics_extra_bytes(cells: int, levels: int, suite: str | None, *, card: CardProfile | None = None,
                                numerics: str | None = None) -> int:
    """What strict numerics add to one process of ``suite`` holding ``cells`` columns on ``card``, over the default
    numerics its measured runs were made with (:data:`STRICT_RADIATION_ROWS`); 0 for default numerics, for a suite
    with no row, and for a state switch's key (binary32 is refused under strict).  ``numerics`` None: this process's
    mode (``woof.hex.numerics``).  ``card`` None: the known card that holds the most threads, so a price with no card
    named never under-states the store."""

    if numerics is None:
        from . import numerics as _numerics
        numerics = _numerics.mode()
    if str(numerics).strip().lower() != "strict" or suite is None:
        return 0
    rows = [row for row in STRICT_RADIATION_ROWS if row.suite == suite]
    if not rows:
        return 0
    threads = (int(card.resident_threads) if card is not None
               else max(int(profile.resident_threads) for profile in KNOWN_CARDS.values()))
    return max(row.extra_bytes(int(cells), int(levels), threads) for row in rows)


def arwen_suite_floor_bytes(cells: int, levels: int, suite: str | None,
                             run_margin: float | None = None, *, ngw_store_bytes: int = 0,
                             card: CardProfile | None = None, numerics: str | None = None) -> int | None:
    """Bytes one member of ``suite`` alone on one card needs free on the WOOF-ArWen route, from that suite's own measured
    whole runs (:func:`arwen_suite_curve_mib`) plus :data:`ROUTE_RUN_MARGIN` (or ``run_margin``, the door's
    ``--memory-margin``); None for a suite with no runs there (its price is the footprint row alone).

    ``ngw_store_bytes``: the opt-in drag's local-memory store, which the caller adds on top of this floor
    (``woof.hex.arwen_ngw.admission_bytes``).  With it, the floor plus the store is also never under the suite's runs
    with the drag on plus the margin.

    ``card`` and ``numerics``: under strict numerics the measured increment over the default-numerics runs
    (:func:`strict_numerics_extra_bytes`, on ``card``'s threads) is added with the margin, after the completed-shape
    cap, which is evidence of a default-numerics run only.

    gfs_v17 on woof before 3.0.18: the drag coordinate's step-1 copy (:func:`gfs_v17_step_one_copy_bytes`, one
    interface field of ``cells`` columns), which no measured run held.  It is added to the curve after the margin,
    unscaled (its size is exact; the margin is for the spread of measured peaks).  A completed shape's ask
    (:func:`completed_shape_cap_mib`) holds it only in the room that ask leaves over its own run's peak plus the
    margin, and rises by the rest."""

    floor = _suite_floor_bytes(cells, levels, suite, run_margin, ngw_store_bytes=ngw_store_bytes, card=card,
                               numerics=numerics, copy_processes=1)
    # Every run this is read from held the physics' whole scratch block; a card without room for it holds a smaller one.
    from .physics_scratch import saving_bytes
    return None if floor is None else floor - saving_bytes(cells, levels, suite)


def gfs_v17_step_one_copy_bytes(mesh_cells: int, levels: int, suite: str | None, *, processes: int = 1) -> int:
    """What ``processes`` gfs_v17 host processes allocate at step 1 on woof before 3.0.18, each copying the
    registered drag coordinate into one interface field of the whole mesh (``mesh_cells`` columns) at the width of
    the state the price key ``suite`` names; 0 for every other suite and engine (``woof.hex.gfs_v17_drag_coordinate``).

    THE BREAKAGE IT PREVENTS (woof hex 0.7.12): since the drag coordinate comes from the vertical grid (on by default),
    every gfs_v17 forecast registers it at its first step, and gpuwm 3.0.14 to 3.0.17 turn the registration into a
    device array of ``(levels + 1) x mesh`` values held through that step's physics and radiation. No measured run the
    price reads held it (one card registered nothing, and no gfs_v17 rank run is a row), so a shape priced within
    that much of a card's limit could run out of memory at step 1: 35.0 MiB at 60 km and 560.0 MiB at 15 km a
    process in binary32 (70.0 and 1,120.0 MiB in binary64), and on ranks the whole mesh's field in every process."""

    from .gfs_v17_drag_coordinate import step_one_copy_bytes

    return int(processes) * step_one_copy_bytes(int(mesh_cells), int(levels), suite)


def _copy_mib(levels: int, suite: str | None, mesh_cells: int | None, processes: int):
    """MiB of :func:`gfs_v17_step_one_copy_bytes` at a size: one card copies its own columns (``mesh_cells`` None),
    rank processes the whole mesh's whatever their own; None when nothing is copied."""
    if not processes or not gfs_v17_step_one_copy_bytes(1, int(levels), suite):
        return None

    def at(size: int) -> float:
        return gfs_v17_step_one_copy_bytes(int(size) if mesh_cells is None else int(mesh_cells), int(levels), suite,
                                           processes=int(processes)) / MIB
    return at


def _suite_floor_bytes(cells: int, levels: int, suite: str | None,
                       run_margin: float | None = None, *, ngw_store_bytes: int = 0,
                       card: CardProfile | None = None, numerics: str | None = None,
                       copy_mesh: int | None = None, copy_processes: int = 0,
                       copy_suite: str | None = None) -> int | None:
    """:func:`arwen_suite_floor_bytes`, with the step-1 copy of ``copy_processes`` processes (each of ``copy_mesh``
    columns; None: ``cells``) in the state of ``copy_suite`` (None: ``suite``; the plain suite's cap on a switch's
    key keeps the key's own width); ``copy_processes`` 0: the measured runs, the margin and the caps alone."""

    curve = arwen_suite_curve_mib(int(cells), int(levels), suite)
    if curve is None:
        return None
    fraction = _run_margin_fraction(run_margin)
    width = suite if copy_suite is None else copy_suite
    copy = _copy_mib(int(levels), width, copy_mesh, copy_processes)
    added = 0.0 if copy is None else copy(int(cells))
    floor = int(round((curve * (1.0 + fraction) + added) * MIB))
    if ngw_store_bytes:
        on = arwen_suite_curve_mib(int(cells), int(levels), suite, ngw=True)
        if on is not None:
            floor = max(floor, int(round((on * (1.0 + fraction) + added) * MIB)) - int(ngw_store_bytes))
    else:
        # A shape no larger than one that completed on a card is never priced above it (ARWEN_CARD_FITS), and one
        # larger is priced on from it, with no step (completed_shape_cap_mib).
        cap = completed_shape_cap_mib(int(cells), int(levels), suite, run_margin, copy=copy)
        if cap is not None:
            floor = min(floor, int(round(cap[0] * MIB)))
    plain = switch_base_suite(suite)
    if plain is not None:
        # A state switch's key is never priced above the plain suite at the same shape (switch_base_suite); the copy
        # is the key's own state's.
        capped = _suite_floor_bytes(int(cells), int(levels), plain, run_margin, ngw_store_bytes=ngw_store_bytes,
                                    card=card, numerics=numerics, copy_mesh=copy_mesh, copy_processes=copy_processes,
                                    copy_suite=width)
        if capped is not None:
            floor = min(floor, capped)
    else:
        floor += int(round(strict_numerics_extra_bytes(int(cells), int(levels), suite, card=card, numerics=numerics)
                           * (1.0 + fraction)))
    return floor


def gfs_v17_step_one_copy_price_words(cells: int, levels: int, suite: str | None, run_margin: float | None = None,
                                      *, local_cells: Sequence[int] | None = None) -> tuple[int, str]:
    """``(bytes the price adds, words)`` for gfs_v17's step-1 copy (:func:`gfs_v17_step_one_copy_bytes`) in the
    price of one member alone on one card of ``cells`` columns, or (``local_cells``) of the rank processes of one
    card of a member on a mesh of ``cells`` columns; ``(0, "")`` where nothing is copied."""

    processes = 1 if local_cells is None else len(local_cells)
    size = gfs_v17_step_one_copy_bytes(int(cells), int(levels), suite, processes=processes)
    if not size:
        return 0, ""
    from .gfs_v17_drag_coordinate import step_one_copy_words

    words = step_one_copy_words(int(cells), int(levels), suite, processes=processes)
    if local_cells is None:
        added = (_suite_floor_bytes(int(cells), int(levels), suite, run_margin, copy_processes=1)
                 - _suite_floor_bytes(int(cells), int(levels), suite, run_margin))
    else:
        added = (_shared_card_floor_bytes(local_cells, int(levels), suite, run_margin, copy_mesh=int(cells),
                                          copy_processes=processes)
                 - _shared_card_floor_bytes(local_cells, int(levels), suite, run_margin))
    if added >= size - MIB / 10:
        return int(added), f"the price adds {words}"
    room = ("the room a completed run's ask leaves over that run's peak plus the margin (ARWEN_CARD_FITS) holds "
            + (f"{(size - added) / MIB:,.1f} MiB of it" if added > 0 else "it"))
    return int(added), (f"the price adds {added / MIB:,.1f} MiB of {words}; " if added > 0 else f"{words}: ") + room


def _anchor_sizes(levels: int, suite: str) -> list[int]:
    """The measured sizes of ``suite`` at ``levels`` on one card: its completed shapes (:data:`ARWEN_CARD_FITS`) and
    its completed runs (:func:`route_peak_rows`, drag off)."""
    sizes = {int(fit.cells) for fit in ARWEN_CARD_FITS if fit.suite == suite and int(fit.levels) == int(levels)}
    sizes |= {int(peak.cells) for peak in route_peak_rows("arwen", suite)
              if peak.suite == suite and int(peak.levels) == int(levels) and not peak.lower_bound and peak.ranks == 1}
    return sorted(sizes)


def completed_shape_cap_mib(cells: int, levels: int, suite: str | None,
                            run_margin: float | None = None, *, copy=None) -> tuple[float, str] | None:
    """What the completed shapes of ``suite`` (:data:`ARWEN_CARD_FITS`) allow one member alone on one card of
    ``cells`` columns at ``levels`` to be asked, in MiB, with the words that say why; None where none bounds it.

    At or under a completed shape, its ask (:func:`arwen_card_fit`).  Above the largest completed shape under
    ``cells``, where its ask is under the curve plus the margin at its own size, the ask is carried up: straight from
    it to the price at the next measured size (a completed shape's ask, else the curve plus the margin there), and
    past every measured size its ask plus the curve's own rise and the margin.  Between two measured sizes the price
    is straight, as the curve is straight between measured runs.

    ``copy``: MiB a process adds at a size that its completed run did not hold (gfs_v17's step-1 copy,
    :func:`_copy_mib`).  A completed shape's ask holds it in the room the ask leaves over its run's peak plus the
    margin (:attr:`ArwenCardFit.peak_mib`; none where the peak is not recorded) and rises by the rest; the curve plus
    the margin adds it whole; past every measured size its growth past that size is added.

    THE BREAKAGE IT PREVENTS (woof hex 0.7.12 plan check, 18 Dec 2026): a completed shape capped the ask up to its
    own size and not one column past it, so each one was a step: gfs_v17:binary32 at 55 levels asked 31,600 MiB at
    163,842 columns and 35,163.7 MiB at 164,118 (the curve, raised by a superseded floor, plus the margin), 13,112
    MiB at 40,962 columns and 18,522 MiB at 40,963, 87,997 MiB at 655,362 and the curve plus the margin past it.  A
    60 km globe with the smallest 30 km region was refused on a 32 GB card by 3,521 MiB for 276 columns more than the
    shape that completed there."""

    if suite is None:
        return None
    cells, levels = int(cells), int(levels)
    fits = [fit for fit in ARWEN_CARD_FITS if fit.suite == suite and int(fit.levels) == levels]
    if not fits:
        return None
    fraction = _run_margin_fraction(run_margin)
    extra = (lambda size: 0.0) if copy is None else copy

    def held(fit: ArwenCardFit, size: int) -> float:
        # A completed shape's ask with what its run did not hold at ``size``: the room over the run's peak plus the
        # margin takes it first.
        room = 0.0 if fit.peak_mib is None else max(0.0, float(fit.free_mib) - float(fit.peak_mib) * (1.0 + fraction))
        return float(fit.free_mib) + max(0.0, extra(size) - room)

    def priced(size: int) -> float:
        # The price at a measured size: the curve plus the margin, never above a completed shape at least as large.
        fit = arwen_card_fit(size, levels, suite)
        curve = (arwen_suite_curve_mib(size, levels, suite) or 0.0) * (1.0 + fraction) + extra(size)
        return curve if fit is None else min(curve, held(fit, size))

    direct = arwen_card_fit(cells, levels, suite)
    best = None if direct is None else (
        held(direct, cells), f"a completed run of this shape or larger caps it ({direct.receipt.split(';')[0]})")
    under = [fit for fit in fits if int(fit.cells) < cells]
    if under:
        low = max(int(fit.cells) for fit in under)
        ask = priced(low)
        curve_low = (arwen_suite_curve_mib(low, levels, suite) or 0.0)
        later = [size for size in _anchor_sizes(levels, suite) if size > low]
        if ask < curve_low * (1.0 + fraction) + extra(low) and not any(size < cells for size in later):
            following = next((size for size in later if size >= cells), None)
            if following is not None:
                top = max(priced(following), ask)
                carried = ask + (top - ask) * (cells - low) / (following - low)
                words = (f"straight from the {ask:,.1f} MiB the completed {low:,}-column shape asks to the "
                         f"{top:,.1f} MiB priced at the next measured size, {following:,} columns")
            else:
                rise = max(0.0, (arwen_suite_curve_mib(cells, levels, suite) or 0.0) - curve_low)
                carried = ask + rise * (1.0 + fraction) + max(0.0, extra(cells) - extra(low))
                words = (f"the {ask:,.1f} MiB the completed {low:,}-column shape asks, plus the curve's rise past it "
                         f"and the margin")
            if best is None or carried < best[0]:
                best = (carried, words)
    return best


def switch_base_suite(suite: str | None) -> str | None:
    """The plain suite whose state switch's key is ``suite`` (``gfs_v17`` for ``gfs_v17:binary32``); None otherwise.

    THE BREAKAGE THE CAP IT FEEDS PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026): past its last measured level
    count (55) the binary32 key scales its 55-level curve by levels, so 120 km at 127 levels with GPUWM_FWD_SPEED=1
    was priced at 42,768.5 MiB free while the binary64 state of the same shape is held to 31,642.6 MiB by a run that
    completed on a 32 GB card (lease peak 29,116 MiB): a 32 GB card was refused only with the speed switch on.  The
    switch halves the width of the physics state and adds no array, so its key is priced at most at the plain
    suite's price for the same shape; at every shape where both keys were measured the switch's runs held less
    (55 levels: 28,847 against 37,713 MiB at 60 km, 16,838 against 18,184 MiB at 120 km)."""

    if suite is None:
        return None
    for base, (_, key, _) in SUITE_STATE_SWITCHES.items():
        if key == suite and base != suite:
            return base
    return None


def arwen_suite_runs_words(cells: int, levels: int, suite: str | None, run_margin: float | None = None, *,
                           step_one_copy: bool = True) -> str:
    """The measured runs a refusal names: the suite's one-card runs at ``levels`` (all of them where none was run
    there) and what the price reads at ``cells`` before the margin; empty for a suite with none.  Where a completed
    run (:data:`ARWEN_CARD_FITS`) or the plain suite (:func:`switch_base_suite`) caps the price under the curve plus
    the margin, the words name the cap and its run, so the curve quoted beside the ask is never mistaken for it.
    ``step_one_copy``: name gfs_v17's step-1 copy of one member alone on one card
    (:func:`gfs_v17_step_one_copy_price_words`); a rank refusal names its own processes' copies instead."""

    rows = [peak for peak in ARWEN_ROUTE_RUN_PEAKS if peak.suite == suite and peak.ranks == 1 and not peak.ngw]
    gone = superseded_floors(rows)
    rows = [peak for peak in rows if peak not in gone]
    if not rows:
        return ""
    at = [peak for peak in rows if peak.levels == int(levels)] or rows
    named = "; ".join(
        f"{peak.cells:,} columns at {peak.levels} levels "
        + (f"ran out of memory holding {peak.peak_mib:,.0f} MiB" if peak.lower_bound
           else f"held {peak.peak_mib:,.0f} MiB")
        for peak in sorted(at, key=lambda peak: (peak.levels, peak.cells)))
    words = f"{suite} alone on one card: {named}"
    line = arwen_column_level_line(suite)
    if line is not None:
        words += (f"; no size or level count is priced under {line[0]:,.0f} MiB plus "
                  f"{line[1] * MIB:,.0f} bytes a column a level, the line through those runs")
    curve = arwen_suite_curve_mib(int(cells), int(levels), suite)
    if curve is not None:
        words += f" ({curve:,.0f} MiB at {int(cells):,} columns and {int(levels)} levels before the margin)"
        floor = _suite_floor_bytes(int(cells), int(levels), suite, run_margin)
        uncapped = int(round(curve * (1.0 + _run_margin_fraction(run_margin)) * MIB))
        if floor is not None and floor < uncapped:
            cap = completed_shape_cap_mib(int(cells), int(levels), suite, run_margin)
            if cap is not None and floor == int(round(cap[0] * MIB)):
                why = cap[1]
            else:
                why = f"the plain {switch_base_suite(suite) or suite} state's price for this shape caps it"
            words += f"; asked {floor / MIB:,.1f} MiB, not the curve plus the margin: {why}"
    copy = gfs_v17_step_one_copy_price_words(int(cells), int(levels), suite, run_margin)[1] if step_one_copy else ""
    if copy:
        words += f"; {copy}"
    return words


def arwen_shared_card_floor_bytes(local_cells: Sequence[int], levels: int, suite: str | None,
                                  run_margin: float | None = None, *, ngw_store_bytes: int = 0,
                                  card: CardProfile | None = None, numerics: str | None = None,
                                  mesh_cells: int | None = None) -> int | None:
    """Bytes a card needs free for the rank processes of ONE ``suite`` member it holds on the WOOF-ArWen route (their local
    columns ``local_cells``), from the suite's measured runs; None for a suite with none.

    One rank process: the one-card price at its local columns (a process holds what a member of that many columns
    holds alone: its own context, local-memory store, radiation workspace and pools).  Several: the one-card curve
    at all their local columns, plus for each further process the most one was measured to add
    (:data:`ARWEN_SHARED_CARD_PEAKS` less the one-card curve at the same shape), plus the margin.  With the drag on
    (``ngw_store_bytes``, one process's store): every process's store on top, and never under the suite's runs with
    the drag on by the same rule.  The added cost of a further process was measured at 55 levels and is used
    unscaled at other level counts.

    gfs_v17 on woof before 3.0.18: each rank process on this card copies the whole mesh's drag coordinate at step 1
    (:func:`gfs_v17_step_one_copy_bytes` at ``mesh_cells``, the whole mesh's columns; not given, the sum of
    ``local_cells``, which is the mesh only where these ranks hold all of it), combined with the runs as in
    :func:`arwen_suite_floor_bytes`."""

    floor = _shared_card_floor_bytes(local_cells, levels, suite, run_margin, ngw_store_bytes=ngw_store_bytes,
                                     card=card, numerics=numerics, copy_mesh=mesh_cells,
                                     copy_processes=len(local_cells))
    if floor is not None and len(local_cells) == 1 and int(mesh_cells or 0) in (0, int(local_cells[0])):
        from .physics_scratch import saving_bytes   # one process holds the whole mesh: as arwen_suite_floor_bytes
        floor -= saving_bytes(int(local_cells[0]), levels, suite)
    return floor


def _shared_card_floor_bytes(local_cells: Sequence[int], levels: int, suite: str | None,
                             run_margin: float | None = None, *, ngw_store_bytes: int = 0,
                             card: CardProfile | None = None, numerics: str | None = None,
                             copy_mesh: int | None = None, copy_processes: int = 0,
                             copy_suite: str | None = None) -> int | None:
    """:func:`arwen_shared_card_floor_bytes` with the step-1 copies of ``copy_processes`` processes of ``copy_mesh``
    columns each (None: the card's own columns), in the state of ``copy_suite`` (None: ``suite``); ``copy_processes``
    0: the measured runs, the margin and the caps alone."""

    ranks = len(local_cells)
    if ranks < 1:
        return None
    total = sum(int(cells) for cells in local_cells)
    curve = arwen_suite_curve_mib(total, int(levels), suite)
    if curve is None:
        return None
    fraction = _run_margin_fraction(run_margin)
    if copy_mesh is not None and int(copy_mesh) == total:
        # These processes hold the whole mesh: their copy is of the card's own columns, as one member alone's is, so
        # one rank process on its card is priced as that member (the completed shapes' room, at their own sizes).
        copy_mesh = None

    def further(ngw: bool) -> float:
        added = [0.0]
        for peak in ARWEN_SHARED_CARD_PEAKS:
            if peak.suite != suite or peak.ngw != ngw or peak.ranks < 2:
                continue
            alone = arwen_suite_curve_mib(peak.cells, peak.levels, suite, ngw=ngw)
            if alone is not None:
                added.append((float(peak.peak_mib) - alone) / (peak.ranks - 1))
        return max(added)

    width = suite if copy_suite is None else copy_suite
    copy = _copy_mib(int(levels), width, copy_mesh, copy_processes)
    added = 0.0 if copy is None else copy(total)
    need = int(round(((curve + (ranks - 1) * further(False)) * (1.0 + fraction) + added) * MIB))
    if ranks == 1 and not ngw_store_bytes:
        # One rank process on its card: priced as one member alone (completed_shape_cap_mib), with its own copy.
        cap = completed_shape_cap_mib(total, int(levels), suite, run_margin, copy=copy)
        if cap is not None:
            need = min(need, int(round(cap[0] * MIB)))
    plain = switch_base_suite(suite)
    if plain is not None and not ngw_store_bytes:
        # A state switch's key is never priced above the plain suite for the same ranks (switch_base_suite).
        capped = _shared_card_floor_bytes(local_cells, int(levels), plain, run_margin, card=card, numerics=numerics,
                                          copy_mesh=copy_mesh, copy_processes=copy_processes, copy_suite=width)
        if capped is not None:
            need = min(need, capped)
    else:
        # Strict numerics: each rank process holds its own binary64 radiation store and call (STRICT_RADIATION_ROWS).
        need += sum(int(round(strict_numerics_extra_bytes(int(cells), int(levels), suite, card=card, numerics=numerics)
                              * (1.0 + fraction))) for cells in local_cells)
    if ngw_store_bytes:
        need += ranks * int(ngw_store_bytes)
        on = arwen_suite_curve_mib(total, int(levels), suite, ngw=True)
        if on is not None:
            need = max(need, int(round(((on + (ranks - 1) * further(True)) * (1.0 + fraction) + added) * MIB)))
    return need


def native_device_floor_bytes() -> int:
    """The re-derived ``NATIVE_DEVICE_FLOOR``: the x4.163842 requirement."""

    return required_free_bytes(NATIVE_MESH_CELLS)


# ---------------------------------------------------------------------------
# retired arms -- computable, dated, never a gate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FootprintModel:
    """A RETIRED affine row: fixed term plus a per-cell slope.

    This is the shape the footprint-spread and borrowed-row defects retired on 2026-08-27.  It survives
    only so the before arm of a comparison has one home -- see
    :func:`retired_affine_row_floor_bytes`.  It is not a gate and must never
    become one.
    """

    fixed_bytes: float
    bytes_per_cell: float
    provenance: str

    def predict_bytes(self, cells: int) -> float:
        if cells <= 0:
            raise ValueError("cells must be positive")
        return self.fixed_bytes + self.bytes_per_cell * cells

    def max_cells(self, budget_bytes: int, headroom_bytes: int) -> int:
        usable = float(budget_bytes) - float(headroom_bytes) - self.fixed_bytes
        if usable <= 0.0 or self.bytes_per_cell <= 0.0:
            return 0
        return int(usable // self.bytes_per_cell)

    def as_dict(self) -> dict[str, Any]:
        return {
            "fixed_bytes": self.fixed_bytes,
            "fixed_mib": self.fixed_bytes / MIB,
            "bytes_per_cell": self.bytes_per_cell,
            "provenance": self.provenance,
        }


#: The flat headroom the shaped margin retired.  It named no breakage, and it
#: failed by 96 MiB on v6.75.112676 and by 28.2 MiB on v20.80.151649.  Kept
#: computable so a before/after table has one home.  NEVER a gate.
RETIRED_FLAT_HEADROOM_BYTES = 512 * MIB

#: Retired alias, kept so an existing import does not break at a tree that
#: still names it.  It is the RETIRED flat constant, not the model's margin;
#: call ``model.margin_bytes()`` for the number a gate uses.
DEFAULT_HEADROOM_BYTES = RETIRED_FLAT_HEADROOM_BYTES

#: The asserted constant the 2026-08-25 re-derivation retired.
RETIRED_LINEAR_FLOOR_BYTES = 24 * 1024**3


def retired_linear_floor_bytes(cells: int) -> int:
    """What the RETIRED 24 GiB floor demanded at ``cells`` -- before arm only.

    ``24 GiB * cells / 163,842``: 157,285 B per cell, no fixed term.
    NEVER call this to admit or refuse a run.
    """

    if cells <= 0:
        raise ValueError("cells must be positive")
    return RETIRED_LINEAR_FLOOR_BYTES * int(cells) // NATIVE_MESH_CELLS


#: The row the 2026-08-26 re-fit retired.
RETIRED_ROW_20260825 = FootprintModel(
    fixed_bytes=4339.1 * MIB,
    bytes_per_cell=103_696.0,
    provenance=(
        "RETIRED 2026-08-26.  Measured 2026-08-25 on an RTX 5090 "
        "(170 SM) at the converged seam pin, hex 7fe514b + engine 26daaab7e, "
        "both published meshes in one per-allocation ledger session; "
        "evidence/pin-move-335-20260825/.  Superseded by the merged-tip "
        "re-fit at hex 2009db7 -- the same two meshes on the same card "
        "measured 8,874.0 / 20,446.0 MiB there against this row's "
        "8,390.0 / 20,542.0"
    ),
)


def retired_converged_row_floor_bytes(cells: int) -> int:
    """What the RETIRED 2026-08-25 row demanded -- before arm only."""

    if cells <= 0:
        raise ValueError("cells must be positive")
    return (
        int(round(RETIRED_ROW_20260825.predict_bytes(int(cells))))
        + RETIRED_FLAT_HEADROOM_BYTES
    )


#: The row THIS lane retired: the affine row of record from 2026-08-26.  It
#: was measured impeccably and it is the third generation of retired arm in
#: this module, and the three are different KINDS of wrong.  The 24 GiB proxy
#: was never measured.  The 08-25 row measured a different tree.  This one
#: measured the right tree on the right card with the right instrument and
#: had **the wrong shape**: a line in cell count, fitted across a mesh below
#: both tiled-workspace knees and a mesh above both, so it charged card-sized
#: workspace growth as if it were per-cell.
RETIRED_AFFINE_ROW_20260826 = FootprintModel(
    fixed_bytes=5016.5 * MIB,
    bytes_per_cell=98_748.0,
    provenance=(
        "RETIRED 2026-08-27.  Measured 2026-08-26 on an RTX 5090 "
        "(170 SM) at the merged tip, hex 2009db7 + engine 26daaab7e, both "
        "published meshes in one per-allocation ledger session -- the same session this "
        "module's global/170sm core is fitted from.  Retired for SHAPE, not "
        "for provenance: five placed-mesh forecast-door runs spanned "
        "+3.89 % to -6.76 % against it, one mesh with 15,343 more cells "
        "peaked 318 MiB lower, one run overran its own required_free by "
        "96 MiB, and five limited-area culls were over-predicted by "
        "1.2-1.9 GiB each.  evidence/memory-shape-20260827/"
    ),
)


def retired_affine_row_floor_bytes(cells: int) -> int:
    """What the RETIRED 2026-08-26 affine row demanded -- before arm only.

    Every receipt and chart that quotes the affine requirement computes it
    here rather than hand-typing it, because hand-typed before-arm numbers
    are exactly what outlive the constant they came from.

    NEVER call this to admit or refuse a run.
    """

    if cells <= 0:
        raise ValueError("cells must be positive")
    return (
        int(round(RETIRED_AFFINE_ROW_20260826.predict_bytes(int(cells))))
        + RETIRED_FLAT_HEADROOM_BYTES
    )


#: The per-card tier table the shaped rows retired.  It was correct data with
#: no caller: ``forecast_door._resolve_model`` never read it, which is ledger
#: the borrowed-row defect.  Kept computable so the before arm of the borrowed-row defect table has one home;
#: :func:`tier_model` still builds the affine model each row described.
RETIRED_CARD_TIER_ROWS_20260826: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "32gib-170sm": MappingProxyType(
            {
                "tier": "32 GiB",
                "card": "RTX 5090 (32,607 MiB, 170 SM, sm_120)",
                "measured": True,
                "fixed_mib": 5016.5,
                "bytes_per_cell": 98_748.0,
                "basis": "two-point per-allocation ledger fit at the merged tip, 2026-08-26",
            }
        ),
        "16gib-70sm": MappingProxyType(
            {
                "tier": "16 GiB",
                "card": "RTX 5070 Ti (16,303 MiB, 70 SM, sm_120)",
                "measured": True,
                "fixed_mib": 1774.0,
                "bytes_per_cell": 115_143.0,
                "basis": "two-point per-allocation ledger fit at hex 5252421, 2026-08-25",
            }
        ),
        "10gib-68sm": MappingProxyType(
            {
                "tier": "10 GiB",
                "card": "RTX 3080 (10,240 MiB, 68 SM, sm_86, WDDM)",
                "measured": True,
                "fixed_mib": 2483.0,
                "bytes_per_cell": 98_748.0,
                "basis": (
                    "single-point per-allocation ledger row at hex 5252421, 2026-08-25, slope "
                    "borrowed.  RETIRED ALSO FOR A SECOND DEFECT: the "
                    "6,340.5 MiB device-view peak it was derived from includes "
                    "the desktop's 1,142.5 MiB baseline, and the door compares "
                    "against free memory which already excludes it, so this "
                    "row charged the desktop twice"
                ),
            }
        ),
        "12gib": MappingProxyType(
            {
                "tier": "12 GiB",
                "card": "no 12 GiB card exists in the fleet",
                "measured": False,
                "fixed_mib": 5016.5,
                "bytes_per_cell": 98_748.0,
                "basis": (
                    "DERIVED, NOT MEASURED: the of-record 170 SM model quoted "
                    "at a 12 GiB budget.  Superseded by "
                    "device_admission.model_for_card, which derives from the "
                    "card's SM count instead of from its memory size"
                ),
            }
        ),
    }
)

#: Retired alias for the tier table, kept so an existing import resolves.
CARD_TIER_ROWS = RETIRED_CARD_TIER_ROWS_20260826


def tier_model(key: str) -> FootprintModel:
    """The RETIRED affine model one tier row described -- before arm only."""

    row = RETIRED_CARD_TIER_ROWS_20260826[key]
    label = "measured row" if row["measured"] else "DERIVED (not measured)"
    return FootprintModel(
        fixed_bytes=float(row["fixed_mib"]) * MIB,
        bytes_per_cell=float(row["bytes_per_cell"]),
        provenance=f"RETIRED 2026-08-27.  {row['card']} -- {label}: {row['basis']}",
    )


# ---------------------------------------------------------------------------
# the derivation, machine-readable
# ---------------------------------------------------------------------------
FLOOR_DERIVATION: Mapping[str, Any] = MappingProxyType(
    {
        "derived": "2026-08-27",
        "schema": "gpuwm-hex.device-admission.shaped/v1",
        "ruling": (
            "the four-swaths receipt's named follow-up, 2026-08-27: 'A linear "
            "model in cell count is the wrong shape for a placed mesh: "
            "something other than the cell count is setting the peak.  Until "
            "that is understood the 512 MiB headroom is not sufficient on "
            "this class of mesh.'  This is the shape, and it is arithmetic on "
            "the per-allocation ledger rather than another fit"
        ),
        "model": (
            "peak(cells, card) = core(card, configuration) "
            "+ sum(tiled workspace at min(cells, tile(card))) "
            "+ bytes_per_cell * cells; "
            "required = peak + arena_placement_margin(card) + convention_margin"
        ),
        "what_moved": (
            "the tiled physics workspaces came OUT of the fixed term and OUT "
            "of the slope and became their own term.  Grell-Freitas and YSU "
            "size a global device workspace to min(cells, SMs x blocks/SM x "
            "block) after the local-frame cut, and RRTMG sizes its column "
            "chunk from the card's resident threads after the device-sized radiation chunk.  Both fit "
            "meshes straddle the GF knee (43,520 cells) and the YSU knee "
            "(87,040) on the 170 SM card, so the affine fit charged 2,167 "
            "B/cell of tile growth as per-cell and put the saturated remainder "
            "in a fixed term that a smaller card does not have"
        ),
        "reproduces_the_ledger": {
            "grell_freitas_x1_mib": 1261.97,
            "grell_freitas_x4_mib": 1338.75,
            "ysu_x1_mib": 157.62,
            "ysu_x4_mib": 334.69,
            "shortwave_spcvmc_bytes_170sm": 1_830_420_480,
            "note": (
                "the three sites the per-allocation ledger records as NOT scaling 4.00x "
                "with a 4x mesh, and the only three; the formulas in this "
                "module reproduce all three from card constants alone"
            ),
        },
        "margin_replaces": (
            "512 MiB flat, shared by every card and every mesh, naming no "
            "breakage.  It failed by 96 MiB on v6.75.112676 (measured 16,236 "
            "MiB against a 16,139.6 MiB required_free) and by 28.2 MiB on "
            "v20.80.151649.  Still computable at "
            "device_admission.RETIRED_FLAT_HEADROOM_BYTES"
        ),
        "retired_rows_computable_at": (
            "retired_affine_row_floor_bytes (2026-08-26 affine row of record), "
            "retired_converged_row_floor_bytes (2026-08-25 row), "
            "retired_linear_floor_bytes (the 24 GiB proxy), "
            "tier_model (the per-card affine tier table)"
        ),
        "open_and_stated": {
            "limited_area_core_is_an_envelope": (
                "the per-allocation instrument has never run on a regional "
                "mesh; the core is the largest of five whole-device residues "
                "and over-predicts four of them by up to 1,337 MiB.  ONE per-allocation ledger "
                "arm on a cull replaces it"
            ),
            "four_swath_spread_not_separated": (
                "the +3.89 %/-6.76 % spread across four placed meshes has a "
                "named mechanism -- arena placement of the 1,745.6 MiB "
                "shortwave block, measured at 1,707.2 MiB in the "
                "construction-diagnostic A/B -- but NO A/B on those four "
                "meshes has been run, so the attribution is inference.  The "
                "settling arm is one per-allocation ledger run per swath mesh with the "
                "pool high-water and the peak-instant site census recorded"
            ),
            "70sm_slope": (
                "115,143 B/cell against the 170 SM card's 96,582 over a lever "
                "arm one fifth as long, same engine pin.  Probably a "
                "short-baseline artefact and treated as the card's own row "
                "because a gate must not under-predict; one per-allocation ledger arm on a "
                "third mesh settles it"
            ),
            "nz_dependence": (
                "the tiled terms are functions of nz; the cores and the slope "
                "were measured only at nz=55 and are NOT re-derivable at "
                "another level count from anything in this module"
            ),
        },
    }
)


#: ``--physics KEY=VALUE`` overrides that only switch MPAS alarms and read per-cell surface planes, so the measured
#: compact rows still price the run.  THE BREAKAGE THIS PREVENTS (global16 prove, 2026-11-06, woof hex 0.4.13 and
#: 0.4.14): any --physics override disqualified the compact row at all three admission gates, so the 60 km global with
#: SST/sea-ice updating (``--physics config_sst_update=.true.``, which the s2s door passes on the MPAS route) was
#: refused on a 16 GB RTX 5070 Ti as a 27,659.5 MiB fitted footprint (request gate) and 29,930,042,163 bytes (MPAS
#: rank gate); the same run is admitted at 15,623,782,400 bytes without the override, and with it ran 10 days at a
#: 15,034 MiB card peak (14,516 MiB in its first day).  Every other key still falls back to the legacy row.
#: ``tempo_inner_seconds`` (TEMPO's inner step, woof.core.tempo_substep) re-uses the one call's buffers n times;
#: ``tempo_sedi_semi`` and ``tempo_decfl`` (its semi-Lagrangian sedimentation) work in the column's own work area.
MEMORY_NEUTRAL_PHYSICS_KEYS = frozenset({"config_sst_update", "config_sstdiurn_update", "config_deepsoiltemp_update",
                                         "tempo_inner_seconds", "tempo_sedi_semi", "tempo_decfl"})


def physics_overrides_move_footprint(items) -> bool:
    """True when any ``--physics KEY=VALUE`` string or ``(key, value)`` pair names a key outside
    :data:`MEMORY_NEUTRAL_PHYSICS_KEYS`."""
    for item in items or ():
        key = item[0] if isinstance(item, (tuple, list)) else str(item).split("=", 1)[0]
        if str(key).strip() not in MEMORY_NEUTRAL_PHYSICS_KEYS:
            return True
    return False

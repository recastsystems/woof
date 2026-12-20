"""The host memory a plan names: what whole runs held in host memory, by command, physics and size.

THE BREAKAGE IT PREVENTS (woof hex 0.7.11 + gpuwm 3.0.17, one RTX 5090 host, 18 Dec 2026): ``mesh-plan
--global-mesh --generate --run`` of a 60 km globe with a 30 km CONUS region (184,939 cells, the door's
convection_permitting + hrrr-like-aerosol, 24 h) held 52,840 MiB of host memory. The plan priced card memory only, and
neither it nor docs/global-vr.md named host memory, so the run was declared 32,000 MiB to its host's pool and went
20,840 MiB over; a 64 GB host would have been at risk. A plan now names the host memory measured runs of its physics
held, what those runs covered (the whole command, or the forecast stage alone), and whether the figure is measured at
the plan's size or derived from a smaller run.

What a figure is: the card runner's measure (``host_mib``: the resident memory of the command's whole process
tree, summed over its processes, the largest 5 s sample while the command ran; resident pages two processes share are
counted in each). Rows are data: a new measured run is a new row, never a new code path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

#: The command a global plan runs with ``--generate --run``: mesh, static, init, the forecast with its live first-look
#: maps, and products, in one process tree.
MESH_PLAN_RUN = "woof hex mesh-plan --global-mesh --generate --run"
#: The global door's forecast stage alone (plan, mesh, static, init and products are commands of their own).
GLOBAL_FORECAST_STAGE = "woof hex global --stage forecast"

#: What each command's measurement covers.
COVERS = {
    MESH_PLAN_RUN: "the whole command: mesh, static, init, the forecast with its live first-look maps, and products",
    GLOBAL_FORECAST_STAGE: "the forecast stage alone (mesh, static, init and products ran as commands of their own)",
}

#: How the figure was measured.
MEASURE = ("the node pool's host_mib: the resident memory of the command's whole process tree, summed over its "
           "processes, the largest 5 s sample while it ran")

#: A plan's size is the measured run's when within this fraction of it (the generator's dry run and the built mesh
#: differ by a few cells).
SIZE_TOLERANCE = 0.01


@dataclass(frozen=True)
class HostRunPeak:
    """One measured run's host peak. ``suite`` is the key the run's card memory is priced under
    (``device_admission.admission_suite``: ``gfs_v17:binary32`` for the GFS physics state in binary32)."""

    id: str
    command: str
    route: str
    suite: str
    profile: str | None
    cells: int
    levels: int
    cards: int
    hours: float
    history_minutes: int
    host_mib: float
    card_mib: float
    receipt: str


HOST_RUN_PEAKS: tuple[HostRunPeak, ...] = (
    HostRunPeak(
        id="mesh-plan-run-g60-conus30-convection_permitting-aerosol-24h",
        command=MESH_PLAN_RUN, route="mpas", suite="convection_permitting", profile="hrrr-like-aerosol",
        cells=184_939, levels=55, cards=1, hours=24.0, history_minutes=180, host_mib=52_840.0, card_mib=22_068.0,
        receipt=("60 km globe with a 30 km lat_lon_box 23-51 N, 127-65 W (g60-conus30, geometry 2), GFS 2026-12-18 "
                 "00Z, 24 h, history every 180 min, fast numerics, the door's default physics in 0.7.11; "
                 "woof hex 0.7.11 + woof 3.0.17; one 32 GB card (RTX 5090), host of 126,204 MiB; card lease "
                 "07:24:32-07:34:24Z: peak vram_mib=22068 host_mib=52840, held 593 s (35,415 MiB already at "
                 "07:27:04Z); 18 Dec 2026")),
    HostRunPeak(
        id="global-forecast-x1.163842-gfs_v17-binary32-1h-0.7.10",
        command=GLOBAL_FORECAST_STAGE, route="arwen", suite="gfs_v17:binary32", profile=None,
        cells=163_842, levels=55, cards=1, hours=1.0, history_minutes=60, host_mib=25_301.0, card_mib=27_286.0,
        receipt=("x1.163842 60 km, gfs_v17 in the binary32 state (WOOF_GFS_V17_FP32_POOL=1; the door's ADMISSION "
                 "line priced gfs_v17:binary32), GFS 2026-12-16 12Z, 1 h, hourly history, fast numerics; woof hex "
                 "0.7.10 (wheel d006ffb2); one 32 GB card (RTX 5090), host of 126,204 MiB; card lease "
                 "07:30:04-07:34:54Z: peak vram_mib=27286 host_mib=25301, held 290 s; "
                 "17 Dec 2026")),
    HostRunPeak(
        id="global-forecast-x1.163842-gfs_v17-binary32-1h-0.7.9",
        command=GLOBAL_FORECAST_STAGE, route="arwen", suite="gfs_v17:binary32", profile=None,
        cells=163_842, levels=55, cards=1, hours=1.0, history_minutes=60, host_mib=28_364.0, card_mib=26_990.0,
        receipt=("the same door and case as the 0.7.10 row on woof hex 0.7.9 + woof 3.0.16; card lease "
                 "(ended 03:26:29Z): peak vram_mib=26990 host_mib=28364, held 250 s; "
                 "17 Dec 2026")),
    HostRunPeak(
        id="mesh-plan-run-g60-box1x1-30km-gfs_v17-binary32-1h",
        command=MESH_PLAN_RUN, route="arwen", suite="gfs_v17:binary32", profile=None,
        cells=164_098, levels=55, cards=1, hours=1.0, history_minutes=60, host_mib=26_331.0, card_mib=27_938.0,
        receipt=("60 km globe with a 1 x 1 degree 30 km lat_lon_box at 38-39 N, 98-97 W (geometry 2, 164,098 cells), "
                 "gfs_v17 in its binary32 default, GFS 2026-12-18 00Z, 1 h, hourly history, fast numerics, status "
                 "complete, 262 maps; woof hex 0.7.12 development sources over the 0.7.10 install + woof "
                 "3.0.16; one 32 GB card (RTX 5090), host of 126,204 MiB; card lease 11:07:16-11:16:20Z: "
                 "peak vram_mib=27938 host_mib=26331, held 544 s (the run's observation scorecard watcher, detached, "
                 "ran on after); 18 Dec 2026")),
)


def _name(suite: str, profile: str | None) -> str:
    return suite + (f" + {profile}" if profile else "")


def plan_host_memory(cells: float, *, route: str, suite: str | None, profile: str | None = None, cards: int = 1,
                     command: str = MESH_PLAN_RUN,
                     rows: Sequence[HostRunPeak] | None = None) -> dict[str, Any]:
    """The host memory a plan of ``cells`` names for this physics (``suite``: the key its card memory is priced
    under) on ``cards`` cards, from the measured runs (:data:`HOST_RUN_PEAKS`), and what it covers.

    The runs of ``command`` when there are any, else those of another command, named. At the smallest measured size
    at or above the plan's, the largest peak there: measured (a run that size or larger held it). Past the largest
    measured size, the largest peak there scaled by cells: derived, and said so. A whole command holds its forecast
    stage, so its figure is never under what runs of the forecast stage alone held, read the same way (THE BREAKAGE
    IT PREVENTS: the whole gfs_v17 command at 164,098 cells held 26,331 MiB, under the 28,364 MiB the forecast stage
    alone held at 163,842 cells in another run; declared at the smaller figure, that run would have gone over). No
    run of this physics on this many cards: no figure, and said so."""
    rows = HOST_RUN_PEAKS if rows is None else rows
    name = _name(str(suite), profile)
    base = {"command": command, "measure": MEASURE, "physics": {"route": route, "suite": suite,
                                                                 **({"profile": profile} if profile else {})}}
    # What the plan's own command held at its largest, whatever its physics: named beside a figure that does not
    # cover that command (or beside no figure), never as the figure.
    whole = max((row for row in rows if row.command == command and int(row.cards) == int(cards)),
                key=lambda row: row.host_mib, default=None)
    context = ("" if whole is None else
               f"; the largest measured `{command}` ({_name(whole.suite, whole.profile)}, {whole.cells:,} cells, "
               f"{whole.hours:g} h) held {whole.host_mib:,.0f} MiB")
    own = [row for row in rows if row.route == route and row.suite == suite and row.profile == profile
           and int(row.cards) == int(cards)]
    if not own:
        return {**base, "figure_mib": None, "measured": False, "covers": None, "rows": [],
                "basis": (f"no run of {name} on {int(cards)} card{'s' if int(cards) > 1 else ''} has a measured host "
                          "peak: no figure" + context)}
    chosen = [row for row in own if row.command == command]
    note = ""
    if not chosen:
        other = max(own, key=lambda row: row.host_mib).command
        chosen = [row for row in own if row.command == other]
        note = f"; no `{command}` of {name} was measured" + context
    ran = chosen[0].command
    x = float(cells)

    def read(runs: Sequence[HostRunPeak]) -> tuple[float, bool, str, list[HostRunPeak], HostRunPeak]:
        sizes = sorted({int(row.cells) for row in runs})
        above = [size for size in sizes if x <= size * (1.0 + SIZE_TOLERANCE)]
        size = above[0] if above else sizes[-1]
        at = [row for row in runs if int(row.cells) == size]
        peak = max(at, key=lambda row: row.host_mib)
        hours = ", ".join(sorted({f"{row.hours:g} h" for row in at}))
        held = (f"{len(at)} run{'s' if len(at) > 1 else ''} of {name} at {size:,} cells ({hours}) held "
                + ("at most " if len(at) > 1 else "") + f"{peak.host_mib:,.0f} MiB ({runs[0].command})")
        if above:
            return peak.host_mib, True, held, at, peak
        return peak.host_mib * x / size, False, f"{held}, scaled by cells to {int(x):,}", at, peak

    figure, measured, held, at, peak = read(chosen)
    basis = f"{'measured' if measured else 'derived'}: {held}"
    if ran == MESH_PLAN_RUN:
        stage = [row for row in own if row.command == GLOBAL_FORECAST_STAGE]
        if stage:
            stage_figure, stage_measured, stage_held, stage_at, stage_peak = read(stage)
            if stage_figure > figure:
                basis += (f"; raised to {stage_figure:,.0f} MiB ({'measured' if stage_measured else 'derived'}: "
                          f"{stage_held}): a whole command holds its forecast stage")
                figure, measured, at, peak = stage_figure, measured and stage_measured, at + stage_at, stage_peak
    return {**base, "figure_mib": round(figure, 1), "measured": measured, "covers": COVERS.get(ran, ran),
            "ran": ran, "rows": [row.id for row in at], "rests_on": asdict(peak), "basis": basis + note}


__all__ = ["COVERS", "GLOBAL_FORECAST_STAGE", "HOST_RUN_PEAKS", "HostRunPeak", "MEASURE", "MESH_PLAN_RUN",
           "SIZE_TOLERANCE", "plan_host_memory"]

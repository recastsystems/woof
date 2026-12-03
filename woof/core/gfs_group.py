"""GFS v17's physics group as data: the call order every gfs_v17 kernel plugs into.

The order is the suite definition file's (ufsatm 88bf5f91 ``suite_FV3_GFS_v17_p8_ugwpv1_tempo.xml``,
groups ``phys_ps`` and ``phys_ts``, a configuration fact), with the surface loop run twice.  Its
microphysics (``mp_tempo`` ... ``maximum_hourly_diagnostics``) is the SDF's last subcycles; on MPAS
it runs after the dycore, as MPAS-in-UFS runs its microphysics group, so :data:`MICROPHYSICS` is
split off and the column route's phase two calls it.

Each port binds its scheme to a name here (``GfsGroup(bindings)``): a callable
``fn(state, ctx)`` that reads and writes :class:`woof.core.gfs_state.GfsState` exactly as the
Fortran scheme reads and writes the CCPP state.  :meth:`GfsGroup.run` calls every slot in order,
the loop slots once per iteration with ``ctx.iteration`` set.  A slot with no binding stops the
group before any slot runs and names every missing slot: a GFS group with a hole in it would not
be GFS v17's group, and the suite's receipt would say it was.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

#: The surface loop's schemes, run ``SURFACE_LOOP_ITERATIONS`` times.
SURFACE_LOOP = ("sfc_diff", "GFS_surface_loop_control_part1", "sfc_nst_pre", "sfc_nst", "sfc_nst_post",
                "noahmpdrv", "sfc_land", "sfc_sice", "GFS_surface_loop_control_part2")
SURFACE_LOOP_ITERATIONS = 2

PHYS_PS_BEFORE_LOOP = ("get_prs_fv3", "GFS_suite_interstitial_1", "GFS_surface_generic_pre",
                       "GFS_surface_composites_pre", "dcyc2t3", "GFS_surface_composites_inter",
                       "GFS_suite_interstitial_2")
PHYS_PS_AFTER_LOOP = ("GFS_surface_composites_post", "sfc_diag", "sfc_diag_post", "GFS_surface_generic_post",
                      "GFS_PBL_generic_pre", "satmedmfvdifq", "GFS_PBL_generic_post", "GFS_GWD_generic_pre",
                      "ugwpv1_gsldrag", "ugwpv1_gsldrag_post", "GFS_GWD_generic_post")
PHYS_TS = ("GFS_photochemistry", "GFS_photochemistry_post", "get_phi_fv3", "GFS_suite_interstitial_3",
           "samfdeepcnv", "GFS_DCNV_generic_post", "samfshalcnv", "GFS_SCNV_generic_post",
           "GFS_suite_interstitial_4", "cnvc90")
MICROPHYSICS = ("mp_tempo", "mp_tempo_post", "GFS_MP_generic_post", "maximum_hourly_diagnostics")
STOCHASTICS = ("GFS_stochastics", "GFS_physics_post")

#: The woof module that ports each slot (docs/gfs-v17.md, "What is ported"); an error names it beside the slot.
OWNERS = {
    "get_prs_fv3": "woof.core.gfs_v17_bind", "get_phi_fv3": "woof.core.gfs_v17_bind",
    "GFS_suite_interstitial_1": "woof.core.gfs_v17_bind", "GFS_suite_interstitial_2": "woof.core.gfs_v17_bind",
    "GFS_suite_interstitial_3": "woof.core.gfs_v17_bind", "GFS_suite_interstitial_4": "woof.core.gfs_v17_bind",
    "GFS_stochastics": "woof.core.gfs_v17_bind", "GFS_physics_post": "woof.core.gfs_v17_bind",
    "dcyc2t3": "woof.core.gfs_radiation",
    **{s: "woof.core.gfs_surface" for s in ("GFS_surface_generic_pre", "GFS_surface_composites_pre",
                                              "GFS_surface_composites_inter", "sfc_diff",
                                              "GFS_surface_loop_control_part1", "GFS_surface_loop_control_part2",
                                              "GFS_surface_composites_post", "sfc_diag", "sfc_diag_post",
                                              "GFS_surface_generic_post")},
    "sfc_sice": "woof.core.gfs_sice_ocean", "satmedmfvdifq": "woof.core.satmedmf",
    "sfc_nst_pre": "woof.ocean.nsst", "sfc_nst": "woof.ocean.nsst", "sfc_nst_post": "woof.ocean.nsst",
    "noahmpdrv": "woof.core.noahmp_gfs", "sfc_land": "woof.core.noahmp_gfs",
    **{s: "woof.core.gfs_v17_bind" for s in ("GFS_PBL_generic_pre", "GFS_PBL_generic_post",
                                               "GFS_GWD_generic_pre", "GFS_GWD_generic_post")},
    "GFS_MP_generic_post": "woof.core.gfs_mp_post", "maximum_hourly_diagnostics": "woof.core.gfs_mp_post",
    "ugwpv1_gsldrag": "woof.core.ugwpv1_gsldrag", "ugwpv1_gsldrag_post": "woof.core.ugwpv1_gsldrag",
    "GFS_photochemistry": "woof.core.gfs_photochem", "GFS_photochemistry_post": "woof.core.gfs_photochem",
    **{s: "woof.core.samf_ccpp" for s in ("samfdeepcnv", "GFS_DCNV_generic_post", "cnvc90")},
    "samfshalcnv": "woof.core.samf_shallow", "GFS_SCNV_generic_post": "woof.core.samf_shallow",
    "mp_tempo": "woof.core.tempo_profile", "mp_tempo_post": "woof.core.tempo_profile",
}


def physics_schedule() -> tuple[tuple[str, int], ...]:
    """Phase one's calls in order as (scheme, surface-loop iteration or 0)."""
    calls = [(s, 0) for s in PHYS_PS_BEFORE_LOOP]
    for it in range(1, SURFACE_LOOP_ITERATIONS + 1):
        calls += [(s, it) for s in SURFACE_LOOP]
    calls += [(s, 0) for s in PHYS_PS_AFTER_LOOP + PHYS_TS]
    return tuple(calls)


def sdf_chain() -> str:
    """The whole SDF physics chain in the reference harness's notation (R/drivers/phys_chain.txt)."""
    loop = "(" + ",".join(SURFACE_LOOP) + f")x{SURFACE_LOOP_ITERATIONS}"
    return ",".join(PHYS_PS_BEFORE_LOOP + (loop,) + PHYS_PS_AFTER_LOOP + PHYS_TS + MICROPHYSICS + STOCHASTICS)


class GfsGroupIncomplete(RuntimeError):
    """A gfs_v17 physics group was asked to run with slots no piece has bound."""


@dataclass
class StepContext:
    dt: float
    kdt: int
    iteration: int = 0
    extra: dict = field(default_factory=dict)


class GfsGroup:
    """Phase one of gfs_v17 as GFS runs it: every slot of :func:`physics_schedule`, bound."""

    def __init__(self, bindings: Mapping[str, Callable]):
        unknown = sorted(set(bindings) - set(OWNERS))
        if unknown:
            raise ValueError(f"no GFS v17 physics slot is named {unknown}")
        self.bindings = dict(bindings)

    def missing(self, schedule=None) -> tuple[str, ...]:
        names = [s for s, _ in (schedule or physics_schedule())]
        return tuple(dict.fromkeys(s for s in names if s not in self.bindings))

    def run(self, state, ctx: StepContext) -> None:
        holes = self.missing()
        if holes:
            raise GfsGroupIncomplete("the GFS v17 physics group cannot run: no binding for "
                                     + ", ".join(f"{s} ({OWNERS[s]})" for s in holes)
                                     + "; GfsV17Bindings.bindings_full() (woof.core.gfs_v17_bind) binds every slot")
        for scheme, iteration in physics_schedule():
            ctx.iteration = iteration
            self.bindings[scheme](state, ctx)
        ctx.iteration = 0

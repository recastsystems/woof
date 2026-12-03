"""GFS v17's physics group order (woof.core.gfs_group).

THE BREAKAGE THIS FILE PREVENTS: gfs_v17's kernels plug into one call order.  If that order drifts
from the suite file's, or a slot with no kernel is skipped silently, the run is not GFS v17's group
and its receipt says it is.
"""

from __future__ import annotations

import pytest

#: The GFS v17 TEMPO suite's physics chain as the Fortran reference harness built it from
#: suite_FV3_GFS_v17_p8_ugwpv1_tempo.xml (the Fortran reference driver's call list).
SDF_CHAIN = (
    "get_prs_fv3,GFS_suite_interstitial_1,GFS_surface_generic_pre,GFS_surface_composites_pre,dcyc2t3,"
    "GFS_surface_composites_inter,GFS_suite_interstitial_2,(sfc_diff,GFS_surface_loop_control_part1,"
    "sfc_nst_pre,sfc_nst,sfc_nst_post,noahmpdrv,sfc_land,sfc_sice,GFS_surface_loop_control_part2)x2,"
    "GFS_surface_composites_post,sfc_diag,sfc_diag_post,GFS_surface_generic_post,GFS_PBL_generic_pre,"
    "satmedmfvdifq,GFS_PBL_generic_post,GFS_GWD_generic_pre,ugwpv1_gsldrag,ugwpv1_gsldrag_post,"
    "GFS_GWD_generic_post,GFS_photochemistry,GFS_photochemistry_post,get_phi_fv3,GFS_suite_interstitial_3,"
    "samfdeepcnv,GFS_DCNV_generic_post,samfshalcnv,GFS_SCNV_generic_post,GFS_suite_interstitial_4,cnvc90,"
    "mp_tempo,mp_tempo_post,GFS_MP_generic_post,maximum_hourly_diagnostics,GFS_stochastics,GFS_physics_post")


def test_the_group_is_the_suite_files_order():
    from woof.core import gfs_group

    assert gfs_group.sdf_chain() == SDF_CHAIN
    every = set(gfs_group.OWNERS)
    named = {s for s, _ in gfs_group.physics_schedule()} | set(gfs_group.MICROPHYSICS) | set(gfs_group.STOCHASTICS)
    assert named == every


def test_a_hole_stops_the_group_and_names_its_owner():
    from woof.core import gfs_group

    calls = []
    bindings = {s: (lambda st, ctx, s=s: calls.append((s, ctx.iteration))) for s in gfs_group.OWNERS
                if s != "noahmpdrv"}
    group = gfs_group.GfsGroup(bindings)
    with pytest.raises(gfs_group.GfsGroupIncomplete, match=r"noahmpdrv \(woof\.core\.noahmp_gfs\).*bindings_full"):
        group.run(None, gfs_group.StepContext(dt=360.0, kdt=1))
    assert calls == []


def test_every_slot_runs_once_in_order_and_the_loop_twice():
    from woof.core import gfs_group

    calls = []
    bindings = {s: (lambda st, ctx, s=s: calls.append((s, ctx.iteration))) for s in gfs_group.OWNERS}
    gfs_group.GfsGroup(bindings).run(None, gfs_group.StepContext(dt=360.0, kdt=1))
    assert tuple(calls) == gfs_group.physics_schedule()
    assert [c for c in calls if c[0] == "sfc_diff"] == [("sfc_diff", 1), ("sfc_diff", 2)]
    assert calls[-1] == ("cnvc90", 0)


def test_an_unknown_slot_is_refused():
    from woof.core import gfs_group

    with pytest.raises(ValueError, match="sfc_gfs"):
        gfs_group.GfsGroup({"sfc_gfs": lambda st, ctx: None})


def test_each_owner_is_the_installed_module_that_ports_the_slot():
    """An incomplete group names, beside each slot, the woof module a user can open: an importable module."""
    import importlib.util

    from woof.core import gfs_group

    for slot, owner in gfs_group.OWNERS.items():
        assert owner.startswith("woof.") and importlib.util.find_spec(owner) is not None, (slot, owner)


def test_the_drag_slot_names_its_module_when_a_state_field_is_missing():
    pytest.importorskip("cupy")
    from types import SimpleNamespace

    from woof.core.ugwpv1_gsldrag import GfsV17DragSlot

    slot = GfsV17DragSlot.__new__(GfsV17DragSlot)
    with pytest.raises(KeyError, match=r"\(woof\.core\.ugwpv1_gsldrag\).*x_wind.*woof\.core\.gfs_v17_host"):
        slot(SimpleNamespace(fields={}), None)

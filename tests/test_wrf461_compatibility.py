"""Exhaustive admission agreement with WRF v4.6.1's ported-set matrix."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os

import pytest

from woof.config import RunConfig, validate_run_config
from woof.physics_compat import (
    UnsupportedPhysicsSuiteError,
    WRF_RRTMG_LEGACY,
    WRF_RRTMG_TO_RTE_RRTMGP,
)
from woof.wrf461_compatibility import (
    MATRIX_CELL_COUNT,
    PBL_SURFACE_LAYER_AUTHORITY,
    WRF_COMMIT,
    WRFVerdict,
    iter_compatibility_matrix,
)

# Consumer expectations come from the independent generated declarations.
from woof.physics_registry import implemented_selector_values as _intake_selectors
from woof.physics_registry import consumer_rows_by_selector as _intake_rows
_INTAKE_MP = tuple(sorted(_intake_selectors("microphysics")))
_INTAKE_REFL = tuple(mp for mp in _INTAKE_MP if mp)
_INTAKE_PRODUCERS = tuple(sorted(mp for mp, row in
    _intake_rows("microphysics", "reflectivity_input_species").items()
    if row is not None))
_INTAKE_NATIVE = tuple(sorted(set(_INTAKE_REFL) - set(_INTAKE_PRODUCERS)))
_INTAKE_SNOW = tuple(sorted(mp for mp, row in
    _intake_rows("microphysics", "ring_guard").items()
    if "qs" in (row or {}).get("state_fields", ())))
_INTAKE_SIX = tuple(sorted(mp for mp, row in
    _intake_rows("microphysics", "ring_guard").items()
    if "qg" in (row or {}).get("state_fields", ())))


_RADIATION_SETTINGS = {
    "off": {
        "ra_lw_physics": 0,
        "ra_sw_physics": 0,
    },
    "dudhia-shortwave": {
        "ra_lw_physics": 0,
        "ra_sw_physics": 1,
    },
    "rrtmg-rte-rrtmgp": {
        "ra_lw_physics": 4,
        "ra_sw_physics": 4,
        "wrf_rrtmg_compatibility": WRF_RRTMG_TO_RTE_RRTMGP,
    },
    "rrtmg-legacy": {
        "ra_lw_physics": 4,
        "ra_sw_physics": 4,
        "wrf_rrtmg_compatibility": WRF_RRTMG_LEGACY,
        "ra_rrtmg_variant": "rrtmg_legacy",
    },
    "analytic": {
        "ra_lw_physics": 90,
        "ra_sw_physics": 90,
    },
}


def _run_config(cell) -> RunConfig:
    values = {
        "nx": 4,
        "ny": 3,
        "nz": 49,
        "dx": 1000.0,
        "dy": 1000.0,
        "ztop": 15000.0,
        "dt": 5.0,
        "run_seconds": 0.0,
        "moist": True,
        "mp_physics": cell.mp_physics,
        "sf_sfclay_physics": cell.sf_sfclay_physics,
        "bl_pbl_physics": cell.bl_pbl_physics,
        "sf_surface_physics": cell.sf_surface_physics,
        "num_soil_layers": (
            9 if cell.sf_surface_physics == 3 else
            5 if cell.sf_surface_physics == 1 else 3 if cell.sf_surface_physics == 8 else
            # Pleim-Xiu land defines two soil layers and the run door
            # refuses any other count before it reaches the pairing laws.
            2 if cell.sf_surface_physics == 7 else 4),
        "cu_physics": cell.cu_physics,
        # KF keeps its 5-minute template cadence; GF pins cudt to 0 (it
        # runs on the model step) and cumulus-off carries no cadence.
        "cudt_minutes": 5.0 if cell.cu_physics in (1, 99) else 0.0,
    }
    if cell.sf_surface_physics == 8:
        values["fractional_seaice"] = 1
    values.update(_RADIATION_SETTINGS[cell.radiation])
    return RunConfig(**values)


def test_matrix_has_every_cell_every_citation_and_pinned_counts():
    """Pinned counts, RECOMPUTED when mp_physics=28 joined the mp axis.

    The pins moved 2400 -> 2880 and 1080/360/600/360 ->
    1296/432/720/432 because MP_OPTIONS gained a sixth value.  That every
    verdict count scaled by exactly 6/5 is not an assumption used to derive
    them -- the numbers below were read off the enlarged matrix, and the
    clean ratio is the EVIDENCE that microphysics is an independent axis of
    the WRF v4.6.1 authority table: no cell's verdict depends on which
    microphysics scheme it names, which is exactly what the six per-cell
    citations say (the mp citation is informational, and only the
    PBL/surface-layer pair can be FATAL).  A count that had not scaled by
    6/5 would have meant mp=28 changed a verdict somewhere, and that would
    need a WRF citation, not a pin update.

    Re-pinned when bl_pbl_physics=11 (Shin-Hong) joined the PBL axis:
    2880 -> 3840, and the verdicts moved by exactly the 960 new pbl=11
    cells -- FATAL +480 (the (11,0) and (11,5) SHINHONGSCHEME fatals at
    phys/module_physics_init.F:3702-3704 span 240 cells each), LEGAL +288,
    reconfigured +96 (the no-LSM slice) and not-expressible +96 (the
    analytic slice).  PBL is NOT an independent axis -- the pair verdict is
    exactly where it can be FATAL -- so these did not scale uniformly, and
    each increment was read off the enlarged matrix rather than derived.
    """
    # MP97 adds an independent microphysics axis. The complete walk below
    # checks the new cells and their citations against the measured pins.
    # Integrated axes: 806,400 cells. Counts were measured in
    # logs/batch008-matrix-counts.json and checked by the full admission walk.
    cells = tuple(iter_compatibility_matrix())
    # MAD-WRF (mp 96) joined the mp axis in 3.0.3 on its Registry line:
    # 806,400 -> 831,600 and every verdict below scaled by exactly 33/32,
    # read off the enlarged matrix.
    assert len(cells) == MATRIX_CELL_COUNT == 831600
    assert len({
        (
            cell.mp_physics,
            cell.bl_pbl_physics,
            cell.sf_sfclay_physics,
            cell.sf_surface_physics,
            cell.radiation,
            cell.cu_physics,
        )
        for cell in cells
    }) == MATRIX_CELL_COUNT
    assert all(
        len(cell.citations) in (6, 7)
        and all(
            citation.path and citation.lines and citation.law
            for citation in cell.citations)
        for cell in cells
    )
    # Re-pinned when cu_physics=3 (Grell-Freitas) joined the cumulus
    # axis: 3840 -> 5760.  Cumulus IS an independent axis in WRF v4.6.1 --
    # no other component's legality is conditioned on it -- so every
    # verdict scaled by exactly 3/2 (LEGAL 1584 -> 2376, reconfigured
    # 528 -> 792, FATAL 1200 -> 1800, not-expressible 528 -> 792), and
    # each count below was read off the enlarged matrix, not derived.
    #
    # Re-pinned when cu_physics=16 (New Tiedtke) joined the cumulus axis
    # (5760 -> 7680, every verdict scaled by 4/3) and again when mp_physics
    # 0, 9, 16 and 50 joined the microphysics axis (audit R-012; 7680 ->
    # 12800).  Both are independent axes -- compatibility_cell reads the
    # PBL/surface-layer pair, the radiation label and sf_surface_physics,
    # and takes only a citation from cu_physics and mp_physics -- so every
    # verdict scaled by exactly 4/3 and then 10/6, and each count below was
    # read off the enlarged matrix, not derived.
    #
    # Re-pinned when cu_physics=5 (Grell 3D) joined the cumulus axis on the
    # 2.9.0 line (17600 -> 21120): every verdict scaled by exactly 6/5, read
    # off the enlarged matrix, which is again the evidence that cumulus is
    # an independent axis of the WRF v4.6.1 authority table.
    # And again when cu_physics=96 (New SAS) joined (21120 -> 24640): every
    # verdict scaled by exactly 7/6, read off the enlarged matrix.
    # And again on the 2.9.0 round-2 merge, when mp_physics 2, 3, 4, 5, 24
    # and 106 (the six microphysics ports) joined the eleven-value mp axis
    # beside the cumulus ports (24640 -> 38080): every verdict scaled by
    # exactly 17/11 (LEGAL 10164 -> 15708, reconfigured 3388 -> 5236, FATAL
    # 7700 -> 11900, not-expressible 3388 -> 5236), read off the merged
    # tree's matrix -- the evidence that microphysics stays an independent
    # axis with the new schemes in it.
    # cu_physics=10 adds its independent Registry axis. Counts below were
    # read from the enlarged matrix: 38080 -> 43520, a factor of 8/7.
    assert Counter(cell.verdict for cell in cells) == {
        WRFVerdict.LEGAL_RECONFIGURED: 51480,
        WRFVerdict.NOT_EXPRESSIBLE: 77220,
        WRFVerdict.LEGAL: 260370,
        WRFVerdict.FATAL: 442530,
    }
    # Every represented cumulus value carries its own Registry citation,
    # on the same terms the mp assertion below states.
    assert {cell.cu_physics for cell in cells} == {0, 1, 2, 3, 96, 5, 6, 99, 10, 11, 14, 16, 93, 94, 95}
    # Every represented mp value carries its own Registry citation, so the
    # matrix cannot grow an axis value that is admitted without one.
    assert {cell.mp_physics for cell in cells} == {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 18, 24, 26, 28, 30, 38, 40, 50, 51, 52, 53, 55, 56, 95, 96, 97, 106}
    assert WRF_COMMIT == "d66e442fccc04111067e29274c9f9eaccc3cef28"


def test_pbl_surface_layer_authority_covers_every_represented_pair():
    # Twelve cells until Shin-Hong (bl_pbl_physics=11) was admitted; its
    # four cells follow the SHINHONGSCHEME case, which is YSU's isfc=1 law
    # through WRF's own arm (phys/module_physics_init.F:3702-3704).
    # Plus (0, 89): the ideal SCM surface layer is off the surface-layer
    # axis (WRF assigns it no isfc, AXIS_EXCLUSIONS), and PBL off is the
    # one pairing WRF defines for it and the registry admits.
    assert len(PBL_SURFACE_LAYER_AUTHORITY) == 49
    from itertools import product
    from woof.wrf461_compatibility import PBL_OPTIONS, SURFACE_LAYER_OPTIONS
    assert set(PBL_SURFACE_LAYER_AUTHORITY) == (
        set(product(PBL_OPTIONS, SURFACE_LAYER_OPTIONS)) | {(0, 89)})
    legal = {
        pair for pair, (verdict, _citation)
        in PBL_SURFACE_LAYER_AUTHORITY.items()
        if verdict is WRFVerdict.LEGAL
    }
    assert legal == {
        (0, 0), (0, 1), (0, 3), (0, 5), (0, 7), (0, 89), (0, 91),
        (1, 1), (1, 91),
        (5, 1), (5, 3), (5, 5), (5, 91),
        (8, 1), (8, 3), (8, 91),
        (7, 1), (7, 7), (7, 91),
        (11, 1), (11, 91),
        (16, 1), (16, 3), (16, 5), (16, 91),
        (99, 1), (99, 91),
    }


def _judged_cloud_optics() -> frozenset[int]:
    """The schemes whose registry row publishes no RTE+RRTMGP coupling.

    Read from the registry rather than typed here: the list grew from
    FAST_SBM alone to Lin, SBU-YLin, NTU, Eta Ferrier and MAD-WRF, and a
    hand-kept copy fell behind each time.
    """
    from woof.physics_registry import consumer_rows_by_selector
    return frozenset(
        mp for mp, row in consumer_rows_by_selector(
            "microphysics", "cloud_optics").items()
        if row["rte_rrtmgp_coupling"] is None)


_JUDGED_CLOUD_OPTICS = _judged_cloud_optics()


def _cells_with_microphysics(mp, pbl_options=None):
    """The represented product restricted to one microphysics value, in
    :func:`iter_compatibility_matrix`'s own axis order."""
    from itertools import product
    from woof.wrf461_compatibility import (
        CUMULUS_OPTIONS, LAND_SURFACE_OPTIONS, PBL_OPTIONS, RADIATION_OPTIONS,
        SURFACE_LAYER_OPTIONS, compatibility_cell)
    pbl_axis = PBL_OPTIONS if pbl_options is None else pbl_options
    for pbl, sfclay, lsm, radiation, cumulus in product(
            pbl_axis, SURFACE_LAYER_OPTIONS, LAND_SURFACE_OPTIONS,
            RADIATION_OPTIONS, CUMULUS_OPTIONS):
        yield compatibility_cell(
            mp_physics=mp, bl_pbl_physics=pbl, sf_sfclay_physics=sfclay,
            sf_surface_physics=lsm, radiation=radiation, cu_physics=cumulus)


#: The pinned verdict totals of the whole product, 831,600 cells (measured
#: on the full walk of 2026-11-13; the history is in the comment below).
#: The split walk of the rel308 sweep reproduces them, 2,054 judged cells
#: for each of the six judged schemes on the axis.
_MATRIX_TOTALS = {
    "admitted": 327081,
    "arwen-judged-cloud-optics": 12324,
    "arwen-structural": 12375,
    "arwen-structural-gf-pbl": 5115,
    "arwen-structural-gfs-rmol": 29700,
    "ssib-named-constraint": 118305,
    "wrf-fatal": 326700,
}


def _expected_counts_for(mp):
    """One microphysics value's share of the pinned totals.

    The microphysics axis is verdict-independent in WRF v4.6.1 and in the
    WOOF-ArWen seams except the judged cloud-optics set: every value carries
    1/len(MP_OPTIONS) of each total, and a judged scheme moves its
    RTE+RRTMGP cells (2,054 each) from admitted to the judged refusal. The
    registry judges schemes the axis does not carry too (mp 27); only those
    on the axis share the count.
    """
    from woof.wrf461_compatibility import MP_OPTIONS
    share = {key: value // len(MP_OPTIONS) for key, value in _MATRIX_TOTALS.items()
             if key != "arwen-judged-cloud-optics"}
    judged = (_MATRIX_TOTALS["arwen-judged-cloud-optics"]
              // len(_JUDGED_CLOUD_OPTICS & set(MP_OPTIONS)))
    share["admitted"] = (_MATRIX_TOTALS["admitted"]
                         + _MATRIX_TOTALS["arwen-judged-cloud-optics"]) // len(MP_OPTIONS)
    if mp in _JUDGED_CLOUD_OPTICS:
        share["admitted"] -= judged
        share["arwen-judged-cloud-optics"] = judged
    return Counter(share)


def test_the_per_microphysics_shares_sum_to_the_pinned_totals():
    """The split below covers the whole product and nothing else."""
    from woof.wrf461_compatibility import MP_OPTIONS
    # The split walks the same cells as the whole product, in its order.
    split = (cell for mp in MP_OPTIONS for cell in _cells_with_microphysics(mp))
    count = 0
    for whole, part in zip(iter_compatibility_matrix(), split, strict=True):
        assert whole == part
        count += 1
    assert count == MATRIX_CELL_COUNT
    # The registry also judges schemes the axis does not carry (mp 27).
    assert len(_JUDGED_CLOUD_OPTICS & set(MP_OPTIONS)) == 6
    total = Counter()
    for mp in MP_OPTIONS:
        total.update(_expected_counts_for(mp))
    assert dict(total) == _MATRIX_TOTALS


def wrf461_mp_cases() -> tuple[int, ...]:
    """Every microphysics selector on the represented compatibility axis."""
    from woof.wrf461_compatibility import MP_OPTIONS
    return tuple(MP_OPTIONS)


def shard_mp_axis(
    shard_index: int,
    shard_count: int,
    options: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Deterministic disjoint shard of the microphysics axis.

    Every ``mp`` case is independent (no shared mutable module state or locks),
    so Stage 1 runners can fan the 33 cases across workers by test nodeid
    or ``-k``.  Collection itself is never narrowed by the environment: a
    variable that shrank the parametrization would let a Stage 1 run report
    the file as covered while most of its cases never ran, and no gate that
    reads the JUnit by file could see it.  The driver's by-test split
    (r5_split) already gives each case its own part.
    """
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1, got {shard_count}")
    if not (0 <= shard_index < shard_count):
        raise ValueError(
            f"shard_index {shard_index} out of range for shard_count {shard_count}"
        )
    axis = wrf461_mp_cases() if options is None else tuple(options)
    return tuple(axis[shard_index::shard_count])


def _mp_axis():
    return wrf461_mp_cases()


def _wrf461_cell_workers() -> int:
    """Bounded worker count for optional per-mp cell evaluation.

    Defaults to 1 so xdist and multi-slot Stage 1 runners never oversubscribe
    the host; callers running a single heavy ``mp`` case on spare cores may
    opt in via ``WOOF_WRF461_CELL_WORKERS``. ``WOOF_TEST_SERIAL=1`` always
    forces serial execution.
    """
    if os.environ.get("WOOF_TEST_SERIAL", "").strip().lower() in ("1", "true", "yes"):
        return 1
    raw = os.environ.get("WOOF_WRF461_CELL_WORKERS", "").strip()
    if not raw:
        return 1
    requested = int(raw)
    if requested < 1:
        raise ValueError("WOOF_WRF461_CELL_WORKERS must be >= 1")
    available = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    return max(1, min(requested, available))


def _evaluate_mp_cells(mp: int, pbl_subset: tuple[int, ...] | None = None) -> Counter:
    """Validate every cell for ``mp`` (optionally restricted to ``pbl_subset``)."""
    observed = Counter()
    for cell in _cells_with_microphysics(mp, pbl_options=pbl_subset):
        cfg = _run_config(cell)
        if cell.sf_surface_physics == 8:
            # The WRF cell and the implemented radiation adapter are separate
            # authorities. The record route names missing spectral carriers
            # and the required surface/PBL pair rather than falling back.
            rejected = (cell.verdict is WRFVerdict.FATAL
                        or cell.sf_sfclay_physics != 1
                        or cell.radiation != "rrtmg-legacy")
            if rejected:
                with pytest.raises((ValueError, NotImplementedError)) as caught:
                    validate_run_config(cfg)
                assert str(caught.value)
                observed["ssib-named-constraint"] += 1
            else:
                validate_run_config(cfg)
                observed["admitted"] += 1
            continue
        if cell.verdict is WRFVerdict.FATAL:
            with pytest.raises(UnsupportedPhysicsSuiteError) as caught:
                validate_run_config(cfg)
            blocker = caught.value.blockers[0]
            assert blocker.component == (
                "WRF v4.6.1 PBL/surface-layer compatibility")
            assert blocker.selectors == (
                ("sf_sfclay_physics", cell.sf_sfclay_physics),
                ("bl_pbl_physics", cell.bl_pbl_physics),
            )
            assert "phys/module_physics_init.F:" in str(caught.value)
            observed["wrf-fatal"] += 1
        elif cell.sf_sfclay_physics == 3 and cell.bl_pbl_physics in (5, 16):
            # WRF accepts isfc=2. This implementation has no RMOL output
            # for the selected PBL, an independently named ArWen seam.
            with pytest.raises(ValueError, match="GFS.*publishes no RMOL"):
                validate_run_config(cfg)
            observed["arwen-structural-gfs-rmol"] += 1
        elif cell.sf_surface_physics and not cell.sf_sfclay_physics:
            with pytest.raises(ValueError, match=(
                    "requires a surface layer .* exchange coefficients")):
                validate_run_config(cfg)
            observed["arwen-structural"] += 1
        elif cell.cu_physics == 3 and not cell.bl_pbl_physics:
            # The second named structural seam, registered on the
            # grell-freitas option (arwen_pbl_structural_requirement):
            # WRF admits GF with PBL off and reads KPBL=0; ArWen refuses
            # rather than indexing below the column base.
            with pytest.raises(ValueError, match=(
                    "cu_physics=3 .* requires a PBL scheme")):
                validate_run_config(cfg)
            observed["arwen-structural-gf-pbl"] += 1
        elif cell.mp_physics in _JUDGED_CLOUD_OPTICS and cell.radiation == "rrtmg-rte-rrtmgp":
            # A JUDGED cloud-optics exclusion, not a WRF rule (Lin, mp=2, has no
            # effective-radius producer at all): WRF pairs
            # FAST_SBM with RRTMG, but its bin effective-radius integrals
            # are not qualified for the RTE+RRTMGP substitution
            # (woof.core.rrtmgp._NO_CLOUD_OPTICS_COUPLING), so the run door
            # refuses before step 0 and names the legacy-RRTMG remedy; the
            # rrtmg-legacy cells of the same tuples are admitted.
            with pytest.raises((NotImplementedError, ValueError), match=(
                    "rrtmg_legacy")):
                validate_run_config(cfg)
            observed["arwen-judged-cloud-optics"] += 1
        else:
            assert validate_run_config(cfg) is cfg
            observed["admitted"] += 1
    return observed


def _evaluate_mp_cells_job(payload: tuple[int, tuple[int, ...]]) -> Counter:
    mp, pbl_subset = payload
    return _evaluate_mp_cells(mp, pbl_subset)


@pytest.mark.parametrize("mp", _mp_axis())
def test_every_front_door_tuple_agrees_with_the_wrf_matrix(mp):
    """Sweep the full represented product through RunConfig admission.

    One microphysics value per case (831,600 cells walked at once project
    to about 50 minutes at the 3.7 ms a cell measured on a CPU test host,
    past the suite's 900 s timeout); every
    cell is still asserted, and each case's verdict counts are its exact
    share of the pinned totals.

    The only local refusal of a WRF-legal cell is the separately named
    WOOF-ArWen structural seam: an active LSM has no exchange-field writer when
    the surface layer is off.  WRF's analytic disposition is "not
    expressible", not "fatal"; WOOF-ArWen executes it and governance separately
    requires the expert acknowledgement.
    """
    workers = _wrf461_cell_workers()
    if workers <= 1:
        observed = _evaluate_mp_cells(mp)
    else:
        from woof.wrf461_compatibility import PBL_OPTIONS
        pbl_values = tuple(PBL_OPTIONS)
        chunks = [
            (mp, pbl_values[index::workers])
            for index in range(min(workers, len(pbl_values)))
        ]
        observed = Counter()
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            for part in pool.map(_evaluate_mp_cells_job, chunks):
                observed.update(part)

    # Recomputed with mp_physics=28 on the axis: 1650/150/600 -> 1980/180/720,
    # the same 6/5 scaling, which is the front-door half of the statement
    # the matrix test makes about the authority table.  Concretely: all 480
    # mp=28 cells reach a verdict for reasons that have nothing to do with
    # microphysics, so mp=28 adds no new refusal and removes none.
    #
    # Re-pinned when bl_pbl_physics=11 (Shin-Hong) joined the PBL axis: its
    # 960 cells split 480 wrf-fatal (sfclay 0 and 5, the SHINHONGSCHEME
    # case) and 480 admitted.  arwen-structural does not move, because the
    # structural seam is sfclay=0 with an active LSM and every (11, 0) cell
    # is already WRF-fatal before the seam is consulted.
    # Re-measured when cu_physics=3 joined the axis (3840 -> 5760 cells).
    # The 1920 new cu=3 cells split 600 wrf-fatal and 90 lsm-structural on
    # the same seams every cu value carries, plus the NEW named seam: 390
    # (pbl=0, cu=3) cells WRF admits and ArWen refuses -- 480 pbl-off
    # cells at cu=3 minus the 90 whose LSM refusal fires first in
    # validate_run_config's ordering.
    #
    # Re-measured when cu_physics=16 joined the axis (5760 -> 7680).  Its
    # 1920 cells carry NO cumulus-specific refusal at all -- New Tiedtke
    # reads no KPBL, so the seam that gives GF its 390 cells does not
    # exist for it -- and they split exactly as the cumulus-off cells do:
    # 600 wrf-fatal, 90 lsm-structural, 1230 admitted.  That the two
    # cumulus schemes split differently is the point of the count: the GF
    # seam is a scheme's own read, not a cumulus-slot rule.
    #
    # Re-measured when mp 0/9/16/50 joined the axis (7680 -> 12800, audit
    # R-012).  None of the four adds a refusal or removes one: the
    # RTE+RRTMGP adapter derives Milbrandt-Yau's radii from the scheme's
    # own moments (woof/core/rrtmgp.py), so the cloud-optics seam that
    # once refused mp=9 on that radiation pair no longer exists and every
    # mp=9 cell reaches the same verdict its neighbours do.  wrf-fatal, the
    # LSM seam and the GF/PBL seam therefore all scaled by exactly 10/6,
    # and every count below was read off the enlarged walk.
    #
    # Re-measured for 2.8.9 when the run door began refusing FAST_SBM on the
    # RTE+RRTMGP pair (the registry already did): 151 mp=30 cells move from
    # admitted to the judged cloud-optics refusal -- every mp=30 RTE+RRTMGP
    # cell that no earlier WRF-fatal or structural rule refuses.  Nothing
    # else moved.
    #
    # Re-measured at the 2.8.9 integration, where FAST_SBM (mp 30) and
    # Original cu6 (cu 6) meet: 17600 cells, 12800 * 11/10 * 5/4.
    # wrf-fatal, the LSM seam and the GF/PBL seam scale by both factors
    # exactly; the cloud-optics refusal reaches 192 mp=30 RTE+RRTMGP cells
    # (the 151 measured on the four cumulus values the lane saw, plus 41 at
    # cu=6 that no earlier rule refuses), read off the merged tree's sweep.
    #
    # Re-measured when Grell 3D (cu 5) joined on the 2.9.0 line: 21120 cells.
    # wrf-fatal and the LSM seam scale by 6/5 exactly; the GF/PBL seam does
    # not move (it is a cu=3 rule); the cloud-optics refusal gains 41 cu=5
    # cells, the same 41 cu=6 contributed; the remaining 2214 new cells are
    # admitted.  Every number was read off the merged tree's sweep.
    #
    # And when New SAS (cu 96) joined: 24640 cells; wrf-fatal and the LSM
    # seam x7/6, the GF/PBL seam unchanged, cloud optics +41 (the same 41
    # per added cumulus value), the remaining 2214 new cells admitted.
    # Re-pinned on the 2.9.0 round-2 merge (24640 -> 38080 cells, the six
    # microphysics ports joining the cumulus ports' matrix): wrf-fatal,
    # arwen-structural and the GF-without-PBL refusal scale by exactly 17/11
    # (7700 -> 11900, 1155 -> 1785, 715 -> 1105); the judged cloud-optics
    # refusal doubles (274 -> 548) because Purdue Lin (mp 2) is judged under
    # RTE+RRTMGP exactly as mp 30 is, 274 cells each; the remaining 22742
    # cells are admitted.  Every number was read off the merged tree's sweep.
    # MRF adds 9520 cells: 4648 admitted, 112 cloud-optics refusals and
    # 4760 WRF-fatal pairings. It uses either MM5 surface layer and adds
    # no LSM or GF-without-PBL structural refusal.
    # Combined axes measured by the full walk in batch003-unit-broad-first.xml.
    # The old pins represented only part of the independently merged axes.
    # Re-measured in 3.0.3 (831,600 cells) when MAD-WRF joined the mp axis
    # and the judged cloud-optics set came from the registry: every seam
    # scales by exactly 33/32, and the judged refusal is 2,054 cells for each
    # of its six schemes on the axis (Lin, SBU-YLin, FAST_SBM, NTU, Eta
    # Ferrier, MAD-WRF), where the hand-kept set named three.  Read off the
    # test-host sweep of 2026-11-13.
    # The whole-product totals are _MATRIX_TOTALS; this case asserts its share.
    assert observed == _expected_counts_for(mp)

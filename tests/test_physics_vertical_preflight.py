"""Preparation-time vertical bounds for resolved physics components.

The expected values are the independently audited first-call kernel/adapter
bounds.  Tests deliberately do not import the constants under test.
"""

from __future__ import annotations

import pytest

from woof.physics_compat import (
    PhysicsVerticalPreflightError,
    validate_resolved_physics_vertical_levels,
)


def _selection(nz: int, **overrides):
    selected = {
        "nz": nz,
        "cu_physics": 0,
        "sf_surface_physics": 0,
        "mp_physics": 0,
        "bl_pbl_physics": 0,
        "ra_lw_physics": 0,
        "ra_sw_physics": 0,
        "sf_sfclay_physics": 0,
        "ra_rrtmg_variant": "rte-rrtmgp",
    }
    selected.update(overrides)
    return selected


@pytest.mark.parametrize(
    ("label", "selector", "inside", "outside"),
    (
        ("MYNN PBL", {"bl_pbl_physics": 5}, 5, 4),
        # The PBL column kernels hold one whole column in per-thread local
        # memory at a compiled KMAX, and their implicit vertical solves need
        # a minimum number of interior rows.  Both ends are first-call
        # rejections inside the launcher, so both belong in the preflight.
        ("YSU PBL", {"bl_pbl_physics": 1}, 4, 3),
        ("MYJ PBL", {"bl_pbl_physics": 2}, 128, 129),
        ("MYJ PBL", {"bl_pbl_physics": 2}, 4, 3),
        ("Shin-Hong PBL", {"bl_pbl_physics": 11}, 128, 129),
        ("Shin-Hong PBL", {"bl_pbl_physics": 11}, 4, 3),
        ("SASE PBL", {"bl_pbl_physics": 900}, 128, 129),
        ("SASE PBL", {"bl_pbl_physics": 900}, 2, 1),
        ("Kain-Fritsch cumulus", {"cu_physics": 1}, 8, 7),
        # GF's floor is the inversion-layer search window (kend clamps to
        # ktf-8, the stencil then reaches ktf-1); no upper bound -- the
        # kernel recompiles its level bound through the int-define tier.
        ("Grell-Freitas cumulus", {"cu_physics": 3}, 12, 11),
        ("Kessler microphysics", {"mp_physics": 1}, 256, 257),
        ("WSM6 microphysics", {"mp_physics": 6}, 2, 1),
        ("Thompson microphysics", {"mp_physics": 8}, 2, 1),
        # 1024 since 3.0.18: the fallout compiles deeper capacities
        # (woof.core.thompson_deep, refusal audit row 26).
        ("Thompson microphysics", {"mp_physics": 8}, 1024, 1025),
        ("Morrison microphysics", {"mp_physics": 10}, 2, 1),
        ("Morrison microphysics", {"mp_physics": 10}, 256, 257),
        ("NSSL-2 microphysics", {"mp_physics": 18}, 3, 2),
        ("NSSL-2 microphysics", {"mp_physics": 18}, 256, 257),
        # The four rows the if/elif dispatch never had (audit R-020): each
        # scheme enforced its bound at the first call and nowhere earlier.
        ("Milbrandt-Yau microphysics", {"mp_physics": 9}, 3, 2),
        ("Milbrandt-Yau microphysics", {"mp_physics": 9}, 256, 257),
        ("WDM6 microphysics", {"mp_physics": 16}, 2, 1),
        ("WDM6 microphysics", {"mp_physics": 16}, 80, 81),
        ("P3 microphysics", {"mp_physics": 50}, 1, 0),
        ("New Tiedtke cumulus", {"cu_physics": 16}, 4, 3),
    ),
)
def test_component_owned_model_level_bound_inside_and_outside(
        label, selector, inside, outside):
    receipt = validate_resolved_physics_vertical_levels(
        _selection(inside, **selector))
    assert any(check["component"] == label for check in receipt["checks"])

    with pytest.raises(PhysicsVerticalPreflightError, match=label):
        validate_resolved_physics_vertical_levels(
            _selection(outside, **selector))


def test_rte_rrtmgp_model_plus_cap_bound_inside_and_outside():
    """The default RTE+RRTMGP route admits columns past 128 layers.

    Up to 3.0.7 this preflight refused 104+25=129 under RTE+RRTMGP at the
    stand-alone Planck kernel's pfrac[128], although the default route
    never launches that kernel (3.0.8 lifted the solver's own refusal), so
    woof hex's 145-layer tempo_edmf column was turned away here and
    nowhere else.  The row stays in the receipt with its cap arithmetic;
    it carries no maximum, so no front end reads 128 as a ceiling.
    """
    selector = {
        "mp_physics": 8,
        "ra_lw_physics": 4,
        "ra_sw_physics": 4,
    }
    for nz, total in ((103, 128), (104, 129), (120, 145)):
        receipt = validate_resolved_physics_vertical_levels(
            _selection(nz, **selector), p_top=10000.0)
        rows = {check["component"]: check for check in receipt["checks"]
                if check["component"].startswith("RTE+RRTMGP")}
        longwave = rows["RTE+RRTMGP longwave"]
        assert longwave["above_model_layers"] == 25
        assert longwave["total_layers"] == total
        assert longwave["maximum"] is None
        assert longwave["index_bound_layers_at_default_chunk"] == 2683
        assert rows["RTE+RRTMGP shortwave"]["total_layers"] == nz + 1
        assert rows["RTE+RRTMGP shortwave"]["maximum"] is None


def test_the_rrtmgp_receipt_bound_is_the_solvers_index_bound():
    """The receipt's number is the solver's 32-bit index bound, not a copy.

    It binds the contract constant to ``RRTMGP_INDEX_LIMIT``, the default
    column chunk and the longwave g-point count through the solver's own
    ``check_index_extent``: the largest depth it admits at that chunk is
    the constant, and one more layer is refused.  A change to any of the
    three moves the solver's bound and fails here until the receipt does.
    """
    from woof.config import DEFAULT_COLUMN_CHUNK
    from woof.core import rrtmgp
    from woof.physics_vertical_contract import (
        ACOUSTIC_VERTICAL_LEVEL_BOUNDS,
        RRTMGP_DEFAULT_CHUNK_INDEX_BOUND_LAYERS,
        rrtmgp_above_model_layer_counts,
    )

    # The solver sizes the cube at the larger of the active spectra's
    # g-point counts; longwave's is the larger, so it sets the bound.
    ngpt = rrtmgp.gas_table_shape("lw").ngpt
    assert ngpt >= rrtmgp.gas_table_shape("sw").ngpt
    bound = RRTMGP_DEFAULT_CHUNK_INDEX_BOUND_LAYERS
    assert bound == (rrtmgp.RRTMGP_INDEX_LIMIT - 1) // (
        DEFAULT_COLUMN_CHUNK * ngpt) - 1
    rrtmgp.check_index_extent(DEFAULT_COLUMN_CHUNK, bound, ngpt)
    with pytest.raises(ValueError, match="32-bit indices"):
        rrtmgp.check_index_extent(DEFAULT_COLUMN_CHUNK, bound + 1, ngpt)
    # Why the preflight records it and does not refuse by it: the deepest
    # column the acoustic core admits, under the deepest cap any top below
    # 1000 hPa builds, stays under it at the default chunk.
    deepest_cap, _ = rrtmgp_above_model_layer_counts(99_999.0)
    assert ACOUSTIC_VERTICAL_LEVEL_BOUNDS[1] + deepest_cap < bound


def test_legacy_rrtmg_engine_bounds_inside_and_outside():
    selector = {
        "mp_physics": 8,
        "ra_lw_physics": 4,
        "ra_sw_physics": 4,
        "ra_rrtmg_variant": "rrtmg_legacy",
    }
    receipt = validate_resolved_physics_vertical_levels(
        _selection(63, **selector), p_top=26000.0)
    totals = {
        check["component"]: check["total_layers"]
        for check in receipt["checks"]
        if check["component"].startswith("legacy RRTMG")
    }
    assert totals == {
        "legacy RRTMG longwave": 128,
        "legacy RRTMG shortwave": 64,
    }

    # 3.0.20: the 129th layer runs, and so does every column the acoustic
    # solver admits under any top below 1000 hPa.  Up to 3.0.19 the longwave
    # march was compiled for 128 layers, 115 model levels at the usual top.
    for levels, top in ((64, 26000.0), (116, 5000.0), (1024, 5000.0), (1024, 99_000.0)):
        receipt = validate_resolved_physics_vertical_levels(
            _selection(levels, **selector), p_top=top)
        lw = next(check for check in receipt["checks"] if check["component"] == "legacy RRTMG longwave")
        assert lw["total_layers"] <= lw["maximum"] == 1280
    # SW storage scales with the layer count.
    receipt = validate_resolved_physics_vertical_levels(
        _selection(79, **selector), p_top=5000.0)
    sw = next(check for check in receipt['checks'] if check['component'] == 'legacy RRTMG shortwave')
    assert sw['total_layers'] == 80 and sw['maximum'] is None


@pytest.mark.parametrize("selector", (
    {"bl_pbl_physics": 1}, {"cu_physics": 1}, {"mp_physics": 6}))
def test_deep_columns_start_for_ysu_kf_and_wsm6(selector):
    """Refusal audit, 3 Dec 2026: the 128/128/80 ceilings named no breakage."""
    receipt = validate_resolved_physics_vertical_levels(_selection(200, **selector))
    assert receipt["checks"]


def test_preflight_aggregates_more_than_one_resolved_component_failure():
    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        validate_resolved_physics_vertical_levels(_selection(
            4,
            bl_pbl_physics=5,
            cu_physics=1,
            mp_physics=18,
        ))
    message = str(caught.value)
    assert "MYNN PBL requires nz >= 5" in message
    assert "Kain-Fritsch cumulus requires nz >= 8" in message
    assert "NSSL-2 microphysics" not in message


@pytest.mark.parametrize("p_top", (0.0, 139.2, 10000.0, 26000.0))
def test_lightweight_layer_count_contract_matches_both_runtime_adapters(
        p_top):
    from woof.core.rrtmg_legacy import (
        legacy_radiation_layer_counts as runtime_legacy_counts,
    )
    from woof.core.rrtmgp import (
        rrtmgp_above_model_layer_counts as runtime_rrtmgp_counts,
    )
    from woof.physics_vertical_contract import (
        legacy_radiation_layer_counts,
        rrtmgp_above_model_layer_counts,
    )

    assert rrtmgp_above_model_layer_counts(p_top) == (
        runtime_rrtmgp_counts(p_top))
    assert legacy_radiation_layer_counts(49, p_top) == (
        runtime_legacy_counts(49, p_top))


@pytest.mark.parametrize('count',[0,-1,True,1.5,2**31])
def test_legacy_sw_layer_index_validation(count):
    from woof.core.rrtmg_sw import _radiation_layer_count
    with pytest.raises(ValueError,match='layer count'):
        _radiation_layer_count(count)

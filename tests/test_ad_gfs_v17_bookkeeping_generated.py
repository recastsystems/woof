# SPDX-License-Identifier: Apache-2.0
"""Item #20 verification: all 13 bookkeeping & hand-over twins are GENERATED from forward ASTs, pinned by sha256,
registered in step.py; no hand-written twin of these slots ships beside them."""
from __future__ import annotations

from woof.ad.gfs_v17 import gen_bookkeeping as GEN
from woof.ad.gfs_v17 import handover as HO
from woof.ad.gfs_v17 import interstitials as INT
from woof.ad.gfs_v17 import pins as P
from woof.ad.gfs_v17 import step as S
from woof.ad.gfs_v17.generated import interstitials_gen as GEN_INT
from woof.ad.gfs_v17.generated import handover_gen as GEN_HO

BOOKKEEPING = ("get_prs_fv3", "GFS_suite_interstitial_1", "GFS_suite_interstitial_2", "get_phi_fv3",
               "GFS_suite_interstitial_3", "GFS_suite_interstitial_4", "GFS_PBL_generic_pre", "GFS_PBL_generic_post",
               "GFS_GWD_generic_pre", "GFS_GWD_generic_post", "GFS_photochemistry_post")
HANDOVER = ("gfs_state_in", "gfs_state_out")


def test_generated_bookkeeping_and_handover_match_forward_source():
    assert GEN.check_all() == [], GEN.check_all()


def test_all_13_generated_twins_carry_generator_name_and_sha256_pins():
    assert len(GEN_INT.TWINS) == 11
    assert len(GEN_HO.TWINS) == 2
    assert set(GEN_INT.TWINS) == set(BOOKKEEPING)
    assert set(GEN_HO.TWINS) == set(HANDOVER)
    for mod in (GEN_INT, GEN_HO):
        assert mod.GENERATOR == "woof.ad.gfs_v17.gen_bookkeeping"
        assert len(mod.FORWARD_SHA256) == 64
        for slot, cls in mod.TWINS.items():
            assert cls.generator == mod.GENERATOR
            assert cls.forward_sha256 == mod.FORWARD_SHA256
            assert not P.stale(cls), f"stale pin on generated twin {slot}"


def test_step_registers_generated_twins_not_hand_twins():
    twins = S.registered_twins(check_pins=True)
    for slot in BOOKKEEPING + HANDOVER:
        assert slot in twins, f"{slot} missing from registered_twins"
        assert getattr(twins[slot], "generator", None) == "woof.ad.gfs_v17.gen_bookkeeping", (
            f"{slot} is not a generated twin: {twins[slot]}"
        )


def test_no_hand_written_bookkeeping_or_handover_twin_ships():
    """THE BREAKAGE THIS PREVENTS: hand-written tangent-linear and adjoint twins of the bookkeeping slots and of
    the hand-over shipped beside the generated ones (woof/ad/gfs_v17/interstitials.py, handover.py), outside the
    generator's --check: an edit of the forward could leave them describing another function."""
    import inspect
    assert not hasattr(INT, "TWINS") and not hasattr(HO, "TWINS")
    own = [n for n, o in vars(INT).items() if inspect.isclass(o) and o.__module__ == INT.__name__]
    assert own == ["SlotTwin"], own
    for name in ("state_in_tl", "state_in_ad", "state_out_tl", "state_out_ad"):
        assert getattr(HO, name) is getattr(GEN_HO, name), name

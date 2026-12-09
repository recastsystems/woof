"""Which carriers a split run's post-step seam leaves out, and when it must not.

CPU-hermetic.  The byte-for-byte proof that the pruned seam reproduces the
one-card forecast is ``tests/test_stage_exchange_gpu.py`` (every carrier of
both gate rungs compared with the resident run), on a card.

Breakages these catch:

* a prognostic or a field another step reads in the halo dropped from the seam
  (a wrong forecast next to every seam);
* strict numerics losing p / al / alt from the seam, though its first RK stage
  reads them as the previous step left them;
* SST or sea ice dropped while an ocean or sea-ice model changes them;
* the cumulus or PBL tendencies dropped while a scheme holds them across steps.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tilestream import seam_carriers as sc

NAMES = [
    "state/u", "state/v", "state/w", "state/thp", "state/php", "state/mup",
    "state/qv", "state/qc", "state/p", "state/al", "state/alt", "state/thp0",
    "fields/tsk", "fields/smois", "fields/rainncv", "fields/sst", "fields/xice",
    "fields/t2", "fields/acswdnb", "fields/landmask", "fields/exch_h",
    "driver/radiation_tendencies/rtheta", "driver/radiation_tendencies/ru",
    "driver/cumulus_tendencies/rtheta", "driver/pbl_tendencies/rtheta",
    "driver/pbl_tendencies/rqnc", "driver/rthratenlw", "scratch/mp_rainnc",
    "scratch/refl_10cm", "scratch/h_diabatic",
]


def cfg(**kw):
    return SimpleNamespace(**{**dict(cu_physics=0, bldt=0.0, sf_ocean_physics=0), **kw})


def test_prognostics_and_carried_physics_state_keep_the_seam():
    kept = sc.seam_carriers(cfg(), NAMES, strict=False)
    for name in ("state/u", "state/v", "state/w", "state/thp", "state/php", "state/mup",
                 "state/qv", "state/qc", "fields/tsk", "fields/smois", "fields/rainncv",
                 "driver/radiation_tendencies/rtheta", "driver/rthratenlw",
                 "scratch/h_diabatic", "driver/pbl_tendencies/rqnc"):
        assert name in kept, name
    assert kept == [n for n in NAMES if n in kept], "order must be the inventory's"


def test_default_numerics_leave_out_the_rebuilt_output_static_and_zero_members():
    skipped = sc.off_seam(cfg(), NAMES, strict=False)
    assert skipped == {
        "state/p", "state/al", "state/alt", "state/thp0", "fields/exch_h",
        "fields/sst", "fields/xice", "fields/t2", "fields/acswdnb", "fields/landmask",
        "driver/radiation_tendencies/ru", "driver/cumulus_tendencies/rtheta",
        "driver/pbl_tendencies/rtheta", "scratch/mp_rainnc", "scratch/refl_10cm"}


def test_strict_numerics_keep_the_diagnostics_its_first_stage_reuses():
    kept = sc.seam_carriers(cfg(), NAMES, strict=True)
    for name in sorted(sc.REBUILT & set(NAMES)):
        assert name in kept, name


def test_an_ocean_or_sea_ice_model_keeps_sst_and_ice():
    for case, names in ((cfg(sf_ocean_physics=1), NAMES),
                        (cfg(), NAMES + ["fields/ice_volume"])):
        kept = sc.seam_carriers(case, names, strict=False)
        assert "fields/sst" in kept and "fields/xice" in kept
    kept = sc.seam_carriers(cfg(), NAMES + ["fields/ice_volume"], strict=False)
    assert "fields/ice_volume" in kept


def test_held_cumulus_and_pbl_tendencies_keep_the_seam():
    kept = sc.seam_carriers(cfg(cu_physics=1, bldt=5.0), NAMES, strict=False)
    assert "driver/cumulus_tendencies/rtheta" in kept
    assert "driver/pbl_tendencies/rtheta" in kept


def _inventories():
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parent / "data" / "seam_carrier_inventories.json"
    return json.loads(path.read_text(encoding="utf-8"))["suites"]


@pytest.mark.parametrize("suite", ["hrrr_route", "mp8_suite"])
def test_the_real_inventories_leave_out_exactly_the_reviewed_set(suite):
    """Every carrier of two real 3 km split runs: the post-step seam leaves out exactly the
    recorded set (100 of 299 on the HRRR route, 103 of 260 on the mp 8 suite).  The breakage
    this prevents: a name that falls into a prune set unreviewed (a land state such as snow,
    snowh, sh2o or canwat, which the next step reads in the halo) or one that silently comes
    back; any change to the left-out set must be a reviewed edit of this record."""
    record = _inventories()[suite]
    left_out = sc.off_seam(cfg(), record["names"], strict=False)
    assert sorted(left_out) == record["left_out"]
    for name in ("fields/snow", "fields/snowh", "fields/sh2o", "fields/canwat",
                 "fields/smois", "fields/tslb", "fields/tsk"):
        if name in record["names"]:
            assert name not in left_out, name


def test_without_cumulus_the_five_pruned_tendencies_are_every_cumulus_carrier():
    """With ``cu_physics = 0`` the driver holds only the five required cumulus components; the
    optional ones (rqr, rqi, rqs, rw) stay None and restart's manifest, which the carrier list is
    built from, skips a None component.  So no ``driver/cumulus_tendencies/rqi`` exists to prune.
    The breakage this prevents: an optional cumulus component materialized without a cumulus
    scheme would ride the seam every step (traffic, not a value change) with nothing saying so."""
    from woof.core.physics import _cumulus_optional_tendency_components
    from woof.io.restart import TENDENCY_REQUIRED_COMPONENTS
    assert sc.CUMULUS_TENDENCIES == {f"driver/cumulus_tendencies/{c}" for c in TENDENCY_REQUIRED_COMPONENTS}
    for mp in range(0, 100):
        assert _cumulus_optional_tendency_components(SimpleNamespace(cu_physics=0, mp_physics=mp)) == (), mp
    for suite, record in _inventories().items():
        held = {n for n in record["names"] if n.startswith("driver/cumulus_tendencies/")}
        assert held <= sc.CUMULUS_TENDENCIES, (suite, sorted(held - sc.CUMULUS_TENDENCIES))


def test_halo_read_members_are_named_for_why_they_may_leave_the_seam():
    """T_INIT, the PBL height and RUC's moisture availability are read in the halo: they are
    not output-only, and each sits in the category that says why the seam may skip it."""
    assert "scratch/diff1_theta_initial" in sc.STATIC
    assert "fields/mavail" in sc.STATIC
    assert sc.PBL_DIAGNOSED == {"fields/pblh", "fields/kpbl"}
    for name in ("scratch/diff1_theta_initial", "fields/mavail", "fields/pblh", "fields/kpbl"):
        assert name not in sc.OUTPUT_ONLY, name


def test_no_prognostic_state_member_is_ever_left_out():
    every = set().union(sc.OUTPUT_ONLY, sc.STATIC, sc.STATIC_WITHOUT_OCEAN, sc.REBUILT,
                        sc.SHARED_ZERO, sc.CUMULUS_TENDENCIES, sc.PBL_EVERY_STEP,
                        sc.PBL_DIAGNOSED)
    from tilestream.stage_exchange import DRY_STAGE_FIELDS
    for name in DRY_STAGE_FIELDS + ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "tke"):
        assert f"state/{name}" not in every

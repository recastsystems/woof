"""A named physics profile is accepted at the exporter on its own prepared identity.

The prepared cache's ``identity.domain_config.run`` is the public run document
(woof.experiment._drop_inert_public_run_keys): a key at its default, or one no
selected scheme reads, is left out.  The direct-WRF exporter re-validated a
named profile against that document key by key and read every left-out key as
``None``, so three shipped profiles were refused at preparation on a config that
IS the profile (``woof go`` names the profile by matching the full config):

* morrison-aero-mp40-ysu-mm5-noah-rrtmg-legacy-v1: ``aercu_opt = 0`` is the
  default and is left out;
* thompson-mp8-ysu-mm5-noah-grell-devenyi-rte-rrtmgp-v1: ``cu_diag = 1`` is left
  out under every scheme but Grell 3D.  It is read by nothing on Grell-Devenyi:
  WRF 4.6.1 itself overwrites the namelist value (share/module_check_a_mundo.F
  sets cu_diag = 1 on GD, GF, KF-CuP and G3 and 0 elsewhere), and woof's GD
  carries the cu_diag arrays unconditionally (physics_inventory,
  CUMULUS_STATE_LAYOUTS[93]);
* thompson-graupel-hail-mp38-ysu-mm5-noah-kf-rrtmg-legacy-v1: the Thompson
  generation and table keys at their defaults are left out.

Reported by a user on recast-woof 1.2.4 and 1.1.7.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import warnings

import pytest

import woof.wrf_direct as wrf_direct
from woof.config import RunConfig
import woof.experiment as experiment
from woof.experiment import DomainConfig
from woof.ingest.prepared_cache import prepared_domain_config_identity
from woof.physics_compat import (
    SINGLE_DOMAIN_PHYSICS_PROFILES,
    single_domain_runtime_switches,
    validate_single_domain_physics_profile,
)
from woof.wrf_direct import (
    StockWrfExportUnsupported, _canonical, export_prepared_wrf)

#: The three shipped profiles the exporter refused on 3.0.17.
REFUSED_ON_3017 = (
    "morrison-aero-mp40-ysu-mm5-noah-rrtmg-legacy-v1",
    "thompson-mp8-ysu-mm5-noah-grell-devenyi-rte-rrtmgp-v1",
    "thompson-graupel-hail-mp38-ysu-mm5-noah-kf-rrtmg-legacy-v1",
)


def _run(profile: str, **changes) -> RunConfig:
    """A 3 km single domain whose run config IS ``profile`` (then ``changes``)."""

    return RunConfig(nx=41, ny=41, nz=40, dx=3000.0, dy=3000.0,
                     ztop=20000.0, dt=15.0, run_seconds=60.0,
                     time_step_sound=4,
                     **{**single_domain_runtime_switches(profile), **changes})


def _identity_run(run: RunConfig) -> dict:
    """``identity.domain_config.run`` as the prepared-cache writer records it."""

    domain = DomainConfig(grid_id=1, parent_id=0, i_parent_start=1,
                          j_parent_start=1, parent_grid_ratio=1,
                          parent_time_step_ratio=1, history_interval_s=3600.0,
                          run=run)
    return prepared_domain_config_identity(domain)["run"]


def _cache(root: Path, run: dict) -> Path:
    """A prepared-cache header carrying ``run`` as its identity."""

    root.mkdir(parents=True)
    header = {
        "schema": "gpuwm-prepared-real-cache-v1",
        "status": "READY",
        "identity": {"domain_config": {"run": run}},
        "metadata": {"user": {}},
        "arrays": {},
        "payload_bytes": 0,
    }
    header["content_sha256"] = hashlib.sha256(
        _canonical({key: header[key] for key in (
            "schema", "identity", "metadata", "arrays", "payload_bytes")}
        ).encode("utf-8")).hexdigest()
    (root / "header.json").write_text(
        json.dumps(header, indent=2, sort_keys=True), encoding="utf-8")
    return root


def _front_door(profile: str, run: RunConfig) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return validate_single_domain_physics_profile(profile, config=run)


@pytest.mark.parametrize("profile", REFUSED_ON_3017)
def test_the_exporter_accepts_the_profile_its_cache_was_prepared_as(
        profile, tmp_path, monkeypatch):
    """The reporter's case: the file carries exactly the profile's values."""

    run = _run(profile)
    identity = _identity_run(run)
    # The left-out key the refusal named is still left out: the identity
    # (and every prepared tree's digest) does not move.
    assert set(single_domain_runtime_switches(profile)) - set(identity)

    def marker(*args, **kwargs):
        raise RuntimeError("reached-post-physics-gate")

    monkeypatch.setattr(wrf_direct, "_forcing_interval_indices", marker)
    with pytest.raises((RuntimeError, StockWrfExportUnsupported)) as crossed:
        export_prepared_wrf(
            _cache(tmp_path / "prepared", identity), tmp_path / "static.npz",
            tmp_path / "geometry.json", tmp_path / "wrf-native-input",
            valid_time=datetime(2026, 12, 13, 0), physics_profile=profile)
    # Past the named-profile check: the marker, or the stock-WRF export
    # slot's own refusal, which comes after it.
    assert "selected physics differs" not in str(crossed.value)
    if isinstance(crossed.value, RuntimeError):
        assert str(crossed.value) == "reached-post-physics-gate"


@pytest.mark.parametrize("profile", SINGLE_DOMAIN_PHYSICS_PROFILES)
def test_every_profile_reads_back_as_itself_and_the_receipts_agree(profile):
    """Every shipped profile, and the GFS door's byte check on the receipt.

    gfs_direct compares the exporter's receipt with the front door's
    (``receipt["physics"] != physics_selection`` is a RuntimeError), so the
    exporter's selection from the identity must be the front door's from the
    full config, field for field.
    """

    run = _run(profile)
    identity = _identity_run(run)
    switches = single_domain_runtime_switches(profile)
    view = experiment.public_run_settings(identity, switches)
    assert {name: view.get(name) for name in switches} == switches
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exported = wrf_direct.prepared_profile_selection(profile, identity)
    assert exported == _front_door(profile, run)


def test_a_left_out_key_reads_back_only_as_a_value_the_document_leaves_out():
    """Absent means "left out", never "any value".

    Morrison-aero with the aerosol-aware cumulus coupling on keeps
    ``aercu_opt = 1`` in its identity and is still refused as the profile
    (which pins 0); a config whose identity left the key out at 0 is read
    as 0, and a value the document would have kept is not filled in.
    """

    profile = "morrison-aero-mp40-ysu-mm5-noah-rrtmg-legacy-v1"
    coupled = _identity_run(_run(profile, aercu_opt=1))
    assert coupled["aercu_opt"] == 1
    with pytest.raises(ValueError, match="aercu_opt"):
        wrf_direct.prepared_profile_selection(profile, coupled)

    plain = _identity_run(_run(profile))
    assert "aercu_opt" not in plain
    assert experiment.public_run_settings(plain, {"aercu_opt": 0})["aercu_opt"] == 0
    assert "aercu_opt" not in experiment.public_run_settings(plain, {"aercu_opt": 1})


def test_a_real_difference_in_a_kept_key_is_still_refused():
    """The check still binds: another microphysics under the GD profile."""

    profile = "thompson-mp8-ysu-mm5-noah-grell-devenyi-rte-rrtmgp-v1"
    other = _identity_run(_run(profile, mp_physics=6))
    with pytest.raises(ValueError, match="selected physics differs"):
        wrf_direct.prepared_profile_selection(profile, other)


def test_cu_diag_is_read_by_nothing_on_grell_devenyi_so_either_value_is_the_profile():
    """WRF 4.6.1 overwrites cu_diag from cu_physics (module_check_a_mundo).

    A Grell-Devenyi config written with cu_diag = 0 runs WRF's forced
    cu_diag = 1 all the same, and woof's GD carries the same arrays either
    way, so its identity equals the profile's and it is the profile.
    """

    profile = "thompson-mp8-ysu-mm5-noah-grell-devenyi-rte-rrtmgp-v1"
    assert single_domain_runtime_switches(profile)["cu_diag"] == 1
    written_zero = _identity_run(_run(profile, cu_diag=0))
    assert written_zero == _identity_run(_run(profile))
    wrf_direct.prepared_profile_selection(profile, written_zero)


def test_an_unknown_profile_is_refused_in_the_validator_s_own_words():
    with pytest.raises(ValueError, match="is not a registered fixed template"):
        wrf_direct.prepared_profile_selection(
            "no-such-profile-v1",
            _identity_run(_run("thompson-mp8-ysu-mm5-noah-rte-rrtmgp-v1")))

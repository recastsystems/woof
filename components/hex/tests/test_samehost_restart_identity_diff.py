"""A refused same-host resume names what differs (samehost_restart_v841.identity_diff).

What this prevents: a multi-rank resume refused with only 'mesh, partition, configuration or species differ' (two
digests), so the field that blocked it (1 Dec 2026, gfs_v17 on two ranks resumed into a new work dir) could not be
named without a diagnostic build.
"""
from __future__ import annotations

from types import SimpleNamespace
from dataclasses import dataclass

import pytest

from woof.hex.drivers import samehost_restart_v841 as restart


@dataclass
class _Config:
    config_dt: float = 360.0
    config_output: str = "/runs/a/forecast"


def _host(**config):
    return {"config": _Config(**config), "scalar_names": ["qv"], "physics_backend": "row",
            "constructor_receipt": {"p_top_seed": 30000.0, "init": {"path": "/runs/a/init.nc"}}}


def _ids(host):
    return restart.identity(host=host, grid_sha256="g", layouts_sha256="l", part_sha256="p")


def test_the_differing_configuration_field_is_named():
    a, b = _host(), _host(config_output="/runs/b/forecast")
    lines = restart.identity_diff(_ids(a), _ids(b), restart.identity_detail(host=a), restart.identity_detail(host=b))
    assert lines[0] == "configuration_sha256"
    assert lines[1] == "configuration/config_output: /runs/a/forecast != /runs/b/forecast"


def test_validate_names_it_in_the_refusal():
    a, b = _host(), _host(config_dt=180.0)
    checkpoint = {"schema": restart.SCHEMA, "ranks": [{}], "identity": _ids(a), "identity_detail": restart.identity_detail(host=a)}
    with pytest.raises(ValueError, match="Differs: configuration_sha256; configuration/config_dt: 360.0 != 180.0"):
        restart.validate(checkpoint, expected=_ids(b), schedule={}, rank_count=1,
                         detail=restart.identity_detail(host=b))


def test_an_older_checkpoint_without_detail_still_names_the_key():
    a, b = _host(), _host(config_dt=180.0)
    checkpoint = {"schema": restart.SCHEMA, "ranks": [{}], "identity": _ids(a)}
    with pytest.raises(ValueError, match="Differs: configuration_sha256$"):
        restart.validate(checkpoint, expected=_ids(b), schedule={}, rank_count=1, detail=restart.identity_detail(host=b))


def test_equal_identities_differ_nowhere():
    a = _host()
    assert restart.identity_diff(_ids(a), _ids(a), restart.identity_detail(host=a), restart.identity_detail(host=a)) == []

"""WSM5 (mp=4) and WSM6R (mp=106) mixed nest edges; mp=0 refused by name.

Before 3.0.10 both schemes ran same-scheme nests only: a mixed edge
touching either fell through to the generic "ported selectors are ..."
refusal, although both carry masses every other mass-only scheme already
maps (WSM7, Lin, SBU-YLin) and neither carries a number moment.  These
tests fail on 3.0.9 (7e598eb6da) and pass with the two selectors appended
to PORTED_MP_PHYSICS.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.core import microphysics_transition as mt
from woof.core.microphysics_transition import (
    EDGE_MATRIX_POLICY,
    MP8_TO_MP18_POLICY,
    PORTED_MP_PHYSICS,
    resolve_microphysics_transition,
)

NEW = (4, 106)


def _run(mp: int, *, nested: bool = False, transition=None, **extra):
    cfg = RunConfig(nx=16, ny=16, nz=4, dx=3000.0, dy=3000.0, ztop=10000.0,
                    dt=3.0, run_seconds=9.0, moist=True, moist_cq=True,
                    mp_physics=mp, nested=nested, **extra)
    if transition is not None:
        cfg = replace(cfg, nest_microphysics_transition=transition)
    return cfg


def _new_edges():
    for new in NEW:
        for other in PORTED_MP_PHYSICS:
            if other != new:
                yield (new, other)
                yield (other, new)


def test_wsm5_and_wsm6r_are_appended_not_inserted():
    # Appending keeps every stable host field code where it was.
    assert PORTED_MP_PHYSICS[-2:] == NEW
    assert PORTED_MP_PHYSICS[:12] == (1, 6, 8, 10, 18, 50, 9, 16, 28, 2, 24, 13)
    earlier = {name for mp in PORTED_MP_PHYSICS[:12]
               for name in mt._TARGET_FIELDS[mp]}
    assert set(mt._ALL_EDGE_FIELDS) == earlier
    assert len(mt._EDGE_FIELD_CODES) == len(earlier)
    assert mt._MASS_FIELDS[4] == ("qv", "qc", "qr", "qi", "qs")
    assert mt._MASS_FIELDS[106] == ("qv", "qc", "qr", "qi", "qs", "qg")
    assert mt._MOMENT_FIELDS[4] == () and mt._MOMENT_FIELDS[106] == ()


def test_fifty_new_directed_edges_resolve():
    edges = sorted(set(_new_edges()))
    # 12 earlier partners x 2 schemes x 2 directions, plus 4<->106.
    assert len(edges) == 50
    for source, target in edges:
        contract = resolve_microphysics_transition(
            _run(source), _run(target, nested=True))
        assert contract.mixed
        assert contract.policy_id == EDGE_MATRIX_POLICY
        actions = {row["action"] for row in contract.species_actions()}
        assert "mapped" in actions


def test_wsm6r_graupel_maps_to_graupel_and_enters_wsm5_as_snow():
    into_106 = resolve_microphysics_transition(_run(8), _run(106, nested=True))
    assert into_106.mass_source("qg") == "qg"
    out_of_106 = resolve_microphysics_transition(_run(106), _run(6, nested=True))
    assert out_of_106.mass_source("qg") == "qg"
    into_4 = resolve_microphysics_transition(_run(106), _run(4, nested=True))
    rows = into_4.species_actions()
    # WSM5 has no rimed category: the graupel was dropped here until 3.0.20, now it joins the snow.
    assert {"action": "mapped", "source_field": "qg", "target_field": "qs",
            "reason": "rimed_mass_joins_the_targets_nearest_category"} in [
                dict(r) for r in rows]
    out_of_4 = resolve_microphysics_transition(_run(4), _run(106, nested=True))
    assert out_of_4.mass_source("qg") is None
    # Into a dual-rimed target WSM6R's graupel is graupel, not hail.
    to_nssl = resolve_microphysics_transition(_run(106), _run(18, nested=True))
    assert to_nssl.mass_source("qg") == "qg"
    assert to_nssl.mass_source("qh") is None


def test_mp0_is_refused_by_name_not_by_the_generic_message():
    for source, target in ((0, 8), (8, 0), (0, 4), (106, 0)):
        with pytest.raises(ValueError) as error:
            resolve_microphysics_transition(_run(source),
                                            _run(target, nested=True))
        text = str(error.value)
        assert "REFUSED" in text and "microphysics off" in text
        assert "ported selectors" not in text


def test_published_matrix_carries_every_new_edge():
    import json
    from pathlib import Path

    registry = json.loads((Path(mt.__file__).parents[1]
                           / "physics_registry_v2.json").read_text("utf-8"))
    rows = registry["transitions"]["microphysics-one-way-v1"]["cross_options"]
    published = {(r["parent_option_id"], r["child_option_id"]) for r in rows}
    n = len(PORTED_MP_PHYSICS)
    assert len(rows) == n * (n - 1) == 182
    for pair in (("wsm5-mp4", "wsm6r-mp106"), ("wsm6r-mp106", "wsm5-mp4"),
                 ("thompson-mp8", "wsm6r-mp106"), ("wsm6-mp6", "wsm5-mp4"),
                 ("wsm5-mp4", "nssl2-mp18")):
        assert pair in published
    options = registry["components"]["microphysics"]["options"]
    for oid, masses in (("wsm5-mp4", ["qv", "qc", "qr", "qi", "qs"]),
                        ("wsm6r-mp106", ["qv", "qc", "qr", "qi", "qs", "qg"])):
        row = options[oid]["consumers"]["nest_transition"]
        assert row["mixed_edge_ported"] is True
        assert row["mass_fields"] == masses and row["refusal"] is None


def test_hrrr_route_and_offline_children_admit_the_new_schemes():
    from woof import hrrr_route_inputs, offline_child

    assert {4, 106} <= hrrr_route_inputs.SUPPORTED_MICROPHYSICS
    assert {4, 106} <= offline_child.PARENT_SCHEME_CONTRACT


@pytest.mark.gpu
@pytest.mark.parametrize(("source_mp", "target_mp"), sorted(set(_new_edges())))
def test_new_edges_move_mass_exactly_on_the_card(source_mp, target_mp):
    """Every target field is the parent's mapped mass, bit for bit, or zero,
    and rimed mass the target has no category for is in its nearest one.

    Mass-only targets (4, 106, and their mass-only partners) go through the
    kernel's plain arm; diagnosed moments of two-moment partners must come
    out finite and non-negative.
    """
    import cupy as cp

    shape = (3, 4, 5)
    cell = cp.arange(int(np.prod(shape)), dtype=cp.float32).reshape(shape)
    parent = SimpleNamespace(
        alt=cp.float32(1.0) / (cp.float32(0.7) + cell * cp.float32(0.01)),
        mub2d=cp.full(shape[1:], cp.float32(90000.0)),
        mup=cp.full(shape[1:], cp.float32(100.0)),
        c1h=cp.asarray([0.9, 0.7, 0.5], dtype=cp.float32),
        c2h=cp.asarray([1.0, 2.0, 3.0], dtype=cp.float32),
        thb=cp.full(shape, cp.float32(300.0)),
        thp=cp.zeros(shape, dtype=cp.float32),
        p=cp.full(shape, cp.float32(80000.0)),
    )
    masses = {
        "qv": cp.float32(0.006) + cell * cp.float32(1.0e-5),
        "qc": (cell % 4) * cp.float32(5.0e-6),
        "qr": (cell % 5) * cp.float32(4.0e-6),
        "qi": (cell % 6) * cp.float32(3.0e-6),
        "qs": (cell % 7) * cp.float32(2.0e-6),
        "qg": (cell % 8) * cp.float32(2.5e-6),
        "qh": (cell % 9) * cp.float32(1.5e-6),
    }
    for name in mt._MASS_FIELDS[source_mp]:
        setattr(parent, name, masses[name])
    for name in mt._MOMENT_FIELDS[source_mp]:
        setattr(parent, name, cp.full(shape, cp.float32(1.0e5)))
    contract = resolve_microphysics_transition(
        _run(source_mp), _run(target_mp, nested=True))
    for field in mt.transition_target_fields(contract):
        out = cp.empty(shape, dtype=cp.float32)
        mt.launch_microphysics_edge_parent_field(
            contract, parent, field, out=out, coupled=False)
        host = cp.asnumpy(out)
        assert np.isfinite(host).all(), field
        # Leaving P3 the kernel splits its one ice category by rime state
        # before mapping (p3_edge_exit_reference), so those edges are held
        # to finiteness and sign here and to the P3 reference elsewhere.
        if (field in mt._MASS_FIELDS[target_mp] and target_mp in (4, 106)
                and source_mp != 50):
            src = contract.mass_source(field)
            want = (np.zeros(shape, np.float32) if src is None
                    else cp.asnumpy(masses[src]))
            merged = contract.merged_rimed_masses()
            if merged is not None and merged[1] == field:
                # The sum of the categories that join; one float32 addition each.
                parts = dict.fromkeys((*(("qs",) if field == "qs" else ()), *merged[0]))
                want = sum(cp.asnumpy(masses[name]).astype(np.float64) for name in parts)
                np.testing.assert_allclose(host, want, rtol=2.5e-7, atol=0, err_msg=field)
                continue
            np.testing.assert_array_equal(host, want, err_msg=field)
        else:
            assert (host >= 0.0).all(), field
    cp.cuda.Stream.null.synchronize()

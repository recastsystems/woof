"""What an ensemble map counts, and what the combined file says about it (no CUDA; the Rust reducer where it is built).

Each test holds one repair of 23 December 2026 (the science check of that day): humidity counts at or below its limits,
a matched mean stays between the members of its cell and takes nothing from cells it does not draw, echo below 0 dBZ
counts as 0 dBZ, the weights asked for are the weights counted, a map from part of the members keeps their numbers, and
every forecast cycle draws new members.
"""
from __future__ import annotations

from datetime import datetime
import json
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ensemble import batch_products as bp

VALID = "2026-12-23_00:00:00"


def reduced(renderer, folder, field, stack, *, weights=None, thresholds=None):
    """The Rust reducer's buffers for one field, over the pack form a run writes."""
    from woof import rustwx
    from woof.io.classic_product import ClassicProduct
    folder.mkdir(parents=True, exist_ok=True)
    members, pack = stack.shape[0], folder / "pack.nc"
    with ClassicProduct(pack) as writer:
        for name, size in zip(("pack_member", "south_north", "west_east"), stack.shape):
            writer.createDimension(name, size)
        writer.setncattr("ensemble_diagnostic_contract", "gpuwm-ensemble-diagnostic-spool.v1")
        writer.setncattr("valid_time", VALID)
        writer.createVariable("member_ids", "uint64", ("pack_member",))[:] = np.arange(members, dtype=np.uint64)
        writer.createVariable(field, "float32", ("pack_member", "south_north", "west_east"))[:] = stack
    (request,), _ = bp.default_product_requests((field,), postage_stamp=False)
    plan = bp.product_memory_plan((request,), {field: stack.shape[1:]}, members=members, include_pmm=True)
    outputs, _ = rustwx.reduce_ensemble_diagnostics(renderer, packs=[{"path": pack, "member_ids": tuple(range(members))}],
        member_order=tuple(range(members)), shape=stack.shape[1:], valid_time=VALID, requests=(request,),
        inventory=plan.inventory(members), scratch_directory=folder,
        **({} if weights is None else {"member_weights": list(weights)}))
    return outputs


@pytest.fixture(scope="module")
def renderer():
    from woof import rustwx
    try:
        found = rustwx.find_ensemble_product_renderer(None)
    except Exception:
        found = None
    if found is None:
        pytest.skip("no rw_ensbatch of this tree on this host")
    return found


# ------------------------------------------------------------------------------------------ item 6: humidity

def test_humidity_counts_at_or_below_its_limits(renderer, tmp_path):
    (request,), _ = bp.default_product_requests(("humidity2",))
    assert request.comparison == "le" and request.thresholds == (15.0, 20.0, 30.0)
    # Eight members at 60 percent and two at 18: dry in two of ten. Counted at or above, the map said 100 percent.
    stack = np.full((10, 2, 2), 60, np.float32)
    stack[[2, 7]] = 18
    chance = reduced(renderer, tmp_path, "humidity2", stack)["humidity2:probability"][:, 0, 0]
    np.testing.assert_array_equal(chance, np.float32([0, .2, .2]))


# --------------------------------------------------------------------- items 7 and 8: the matched mean

def broad_rain(members=8, shape=(40, 60), seed=22):
    """Rain everywhere, with one member's core of 60 mm where the other members have little."""
    rng = np.random.default_rng(seed)
    stack = rng.gamma(4.0, 5.0, (members, *shape)).astype(np.float32)
    stack[3, 5:8, 5:8] = 60 + rng.uniform(0, 5, (3, 3))
    stack[:, 25:35, 40:55] += 10
    return stack


@pytest.mark.parametrize("weights", [None, tuple(range(1, 9)), (1, 1, 1, 0, 1, 0, 1, 1)])
def test_a_matched_mean_stays_between_the_members_of_its_cell(renderer, tmp_path, weights):
    stack = broad_rain()
    outputs = reduced(renderer, tmp_path, "rain_total", stack, weights=weights)
    rust = outputs["rain_total:pmm"]
    # Member 3's core does not count where member 3 has no weight.
    counted = stack if weights is None else stack[np.asarray(weights) > 0]
    assert (rust <= counted.max(axis=0)).all() and (rust >= counted.min(axis=0)).all()
    card = bp.probability_matched_mean(stack, outputs["rain_total:mean"], np, weights)
    np.testing.assert_array_equal(card, rust)


@pytest.mark.parametrize("weights", [None, tuple(range(1, 9))])
def test_a_matched_mean_takes_nothing_from_cells_it_does_not_draw(renderer, tmp_path, weights):
    """A regional member that ends at column 30 beside members that cover the map: the values east of it do not enter."""
    stack = broad_rain()
    stack[:, :, 30:] += 50
    stack[6, :, 30:] = np.nan
    inside = reduced(renderer, tmp_path / "inside", "rain_total", stack[:, :, :30].copy(), weights=weights)["rain_total:pmm"]
    whole = reduced(renderer, tmp_path / "whole", "rain_total", stack, weights=weights)
    np.testing.assert_array_equal(whole["rain_total:pmm"][:, :30], inside)
    assert np.isnan(whole["rain_total:pmm"][:, 30:]).all()
    card = bp.probability_matched_mean(stack, whole["rain_total:mean"], np, weights)
    np.testing.assert_array_equal(card, whole["rain_total:pmm"])


# --------------------------------------------------------------------------- item 9: the word for "no echo"

@pytest.mark.parametrize("weights", [None, tuple(range(1, 11))])
def test_no_echo_is_one_number_whatever_a_cloud_scheme_writes(renderer, tmp_path, weights):
    rng = np.random.default_rng(9)
    storms = np.where(rng.random((10, 30, 40)) < 0.2, rng.uniform(5, 60, (10, 30, 40)), np.nan).astype(np.float32)
    storms[:, :8] = np.nan                                                        # nothing in any member's sky
    written = np.full((10, 1, 1), -35, np.float32)
    written[4], written[8] = 0, -99                                               # NSSL among the others, and WRF's own word
    first = reduced(renderer, tmp_path / "as-written", "refl", np.where(np.isnan(storms), written, storms), weights=weights)
    zeros = reduced(renderer, tmp_path / "zeros", "refl", np.where(np.isnan(storms), np.float32(0), storms), weights=weights)
    for kind in ("mean", "spread", "pmm", "probability"):
        np.testing.assert_array_equal(first[f"refl:{kind}"], zeros[f"refl:{kind}"], err_msg=kind)
    assert (first["refl:spread"][:8] == 0).all() and (first["refl:pmm"][:8] >= 0).all()
    assert (first["refl:min"][:8] == -99).all() and (first["refl:max"][:8] == 0).all(), "the members' own values"


def test_the_two_reducers_count_echo_from_the_same_number():
    from pathlib import Path
    assert bp.COUNTED_FROM == {"refl": 0.0}
    source = Path(bp.__file__).parents[2] / "tools/rustwx/crates/rw-wrfbatch/src/ensemble_reduce.rs"
    if source.is_file():
        assert 'if field == "refl" { 0.0 } else { f32::NEG_INFINITY }' in source.read_text(encoding="utf-8")


# ------------------------------------------------------------------------- items 18 and 21: the file

def frame(count=3, *, field="qpf_3h", metadata=None, order=None, weights=None, left_out=(), shape=(4, 5)):
    (request,), _ = bp.default_product_requests((field,), postage_stamp=False)
    limits = len(request.thresholds)
    outputs = {f"{field}:{kind}": np.full(shape, 1, np.uint32 if kind == "finite_count" else np.float32)
               for kind in ("mean", "spread", "min", "max", "finite_count", "pmm")}
    outputs[f"{field}:probability"] = np.zeros((limits, *shape), np.float32)
    outputs[f"{field}:paintball"] = np.zeros((limits, 1, *shape), np.uint64)
    outputs[f"{field}:spaghetti"] = np.zeros((limits, count, shape[0] - 1, shape[1] - 1), np.uint8)
    return SimpleNamespace(calls=1, _xp=np, members=count, fields={field: np.zeros((count, *shape), np.float32)},
                           requests=(request,), outputs=outputs, member_metadata=metadata,
                           member_order=tuple(range(count)) if order is None else order,
                           member_weights=weights, left_out=left_out)


def written(path, products, *, north_first=False, **attributes):
    ny, nx = products.outputs[f"{products.requests[0].field}:mean"].shape
    latitude = np.repeat(np.linspace(35, 35 + 0.027 * (ny - 1), ny, dtype=np.float32)[:, None], nx, axis=1)
    longitude = np.repeat(np.linspace(-98, -98 + 0.033 * (nx - 1), nx, dtype=np.float32)[None], ny, axis=0)
    bp.write_product_frame(path, products, valid_time=VALID, latitude=latitude[::-1] if north_first else latitude,
                           longitude=longitude, global_attrs=attributes or None)
    from woof.netcdf_bridge import open_dataset
    with open_dataset(path) as data:
        return ({name: {key: getattr(data, key) for key in data.ncattrs()} if name is None else
                 {key: getattr(data.variables[name], key) for key in data.variables[name].ncattrs()}
                 for name in (None, *data.variables)})


def test_weighted_maps_are_filed_under_their_weights(tmp_path):
    stack = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    for weights, words in (([.5, .3, .2], "declared roster masses"), ([1, 1, 1], "equal members")):
        products = frame()
        products.fields = {"qpf_3h": stack}
        bp.apply_member_weights(products, weights)
        receipt = json.loads(written(tmp_path / f"{words[:5]}.nc", products)[None]["ensemble_weighting"])
        assert receipt["weighting"] == words
        np.testing.assert_allclose([row["normalized_weight"] for row in receipt["member_weights"]],
                                   np.divide(weights, sum(weights)))


def test_a_map_from_part_of_the_members_keeps_their_numbers():
    rows = tuple({"member_id": member} for member in (5, 6, 9))
    labels, _ = bp._member_stamp_metadata(SimpleNamespace(members=3, member_metadata=rows))
    assert labels == ["Member 6", "Member 7", "Member 10"]
    labels, _ = bp._member_stamp_metadata(SimpleNamespace(members=3, member_metadata=None, member_order=(5, 6, 9)))
    assert labels == ["Member 6", "Member 7", "Member 10"]
    # A whole roster says nothing more than its places, and repeated numbers fall back to the places.
    assert bp._member_stamp_metadata(SimpleNamespace(members=3, member_metadata=None, member_order=(0, 1, 2))) == (None, None)
    assert bp._stamp_order_numbers([{"member_id": 4}, {"member_id": 4}]) == [1, 2]


# ------------------------------------------------------------------------------------- item 18: the weights asked for

def trajectories(sources, weights=None):
    return tuple({"source": source, "cycle": f"2026-12-2{k % 3}T00", **({} if weights is None else {"weight": weights[k]})}
                 for k, source in enumerate(sources))


def request(sources, *, weights=None, masses=None):
    from woof.ensemble.request import EnsembleRequest
    return EnsembleRequest(members=len(sources), recipe="multi-model", trajectories=trajectories(sources, weights),
                           family_weights=masses)


def test_family_masses_become_the_weights_the_run_counts_by():
    from woof.ensemble.member_weights import roster_weights
    from woof.ensemble.request import EnsembleRequest
    sources = ("aifs", "aifs", "gfs", "gfs", "gfs", "gfs", "gfs", "gfs")
    asked = request(sources, masses="ai=0.8,physics=0.2")
    weights = [row["weight"] for row in asked.trajectories]
    np.testing.assert_allclose(weights, [.4, .4] + [.2 / 6] * 6)
    assert roster_weights(range(8), [dict(row, member_id=k) for k, row in enumerate(asked.trajectories)]) == tuple(weights)
    assert EnsembleRequest.from_mapping(asked.receipt()).receipt() == asked.receipt()
    # Nothing asked, or the members' own shares asked: no weight, as before.
    for masses in (None, "ai=0.25,physics=0.75"):
        plain = request(sources, masses=masses)
        assert not any("weight" in row for row in plain.trajectories)
    # A family without mass counts for nothing.
    none = request(sources, masses="ai=1,physics=0")
    assert [row["weight"] for row in none.trajectories] == [.5, .5] + [0.] * 6
    assert EnsembleRequest.from_mapping(none.receipt()).receipt() == none.receipt()


def test_a_set_planned_from_two_kinds_of_model_counts_by_the_masses_asked_for():
    """`woof go --recipe wofs` over several sources."""
    from datetime import timedelta, timezone
    from woof.ensemble.request import EnsembleRequest
    from woof.ensemble.wofs_recipe import WofsOptions, plan_families
    start = datetime(2026, 12, 22, 0, tzinfo=timezone.utc)
    sources = [{"source": "aifs", "members": 1}, {"source": "gfs", "members": 4}]
    def weights(masses):
        ladder = plan_families(sources=sources, cycle=start, start=start, end=start + timedelta(hours=6),
                               options=WofsOptions(members=5, family_weights=masses))
        asked = EnsembleRequest.from_mapping(ladder.ensemble_table())
        return [row.get("weight") for row in asked.trajectories]
    assert weights(None) == [None] * 5
    np.testing.assert_allclose(weights("ai=0.5,physics=0.5"), [.5, .125, .125, .125, .125])


def test_the_family_maps_take_the_members_own_weights_as_the_family_mass():
    from woof.ensemble.family_products import family_roster
    sources, weights = ("aifs",) * 5 + ("gfs",) * 5, [.16] * 5 + [.04] * 5
    asked = request(sources, weights=weights)
    assert asked.family_weights == pytest.approx({"ai": .8, "physics": .2})
    assert [row["weight"] for row in asked.trajectories] == weights
    roster = family_roster([dict(member_id=k, weight=w, provenance=p)
                            for k, (w, p) in enumerate(zip(weights, asked.provenance))])
    np.testing.assert_allclose([row["weight"] for row in roster["members"]], weights)


def test_a_branched_set_counts_its_parents_by_their_own_shares():
    from woof.ensemble.family_products import family_roster
    from woof.ensemble.lineage import build_lineage
    from woof.ensemble.mass_launcher import branch_members
    def parent(k, source, **more):
        base = dict(schema="gpuwm-member-provenance.v1", member=0, rung="source-member", source=source, cycle="2026-12-22T00",
                    lag_hours=0, physics_arm="base", seed=0)
        return dict(parent_id=k, checkpoint=f"/p{k}.npz", provenance=build_lineage(base), **more)
    parents = [parent(0, "aifs")] + [parent(k, "gfs") for k in range(1, 10)]
    def ai_share(parents):
        rows = branch_members(parents, 20)
        roster = family_roster(rows)
        np.testing.assert_allclose([m["weight"] for m in roster["members"]], [row["weight"] for row in rows])
        return sum(m["weight"] for m in roster["members"] if m["family"] == "ai")
    assert ai_share(parents) == pytest.approx(0.10)            # one half before
    assert ai_share([dict(parents[0], weight=0.02)] + [dict(p, weight=0.98 / 9) for p in parents[1:]]) == pytest.approx(0.02)
    # One kind of parent keeps the record it had.
    assert {row["provenance"]["family_weight"] for row in branch_members(parents[1:], 12)} == {1.0}


# ---------------------------------------------------------------------------------------- item 86: the ladder's numbers

def test_a_ladder_draws_new_members_every_cycle_and_the_same_ones_twice():
    from datetime import timedelta, timezone
    from woof.ensemble.request import EnsembleRequest
    from woof.ensemble.seeds import variant_seed
    from woof.ensemble.wofs_recipe import WofsOptions, plan_ladder
    def ladder(day, hour, seed=0):
        start = datetime(2026, 12, day, hour, tzinfo=timezone.utc)
        return plan_ladder(source="gfs", cycle=start, start=start, end=start + timedelta(hours=1),
                           options=WofsOptions(members=8, max_lag_hours=0, base_seed=seed))
    first, again, next_run, other = ladder(22, 0), ladder(22, 0), ladder(22, 6), ladder(22, 0, seed=1)
    assert first.describe() == again.describe() and first.ensemble_table() == again.ensemble_table()
    for changed in (next_run, other):
        assert not {m.seed for m in first.members} & {m.seed for m in changed.members}
        assert all(a.surface != b.surface for a, b in zip(first.members[1:], changed.members[1:]))
    # The run draws its winds and its random physics from the table's number: the same seeds as the plan's.
    asked = EnsembleRequest.from_mapping(first.ensemble_table())
    assert [variant_seed(asked.base_seed, k, asked.member_variants) for k in range(8)] == [m.seed for m in first.members]


def test_a_branched_set_draws_new_members_every_cycle():
    from woof.ensemble.mass_launcher import branch_members
    def seeds(cycle):
        record = dict(source="gfs", cycle=cycle, source_member=None, lag_hours=0, physics_arm="base")
        return [row["seed"] for row in branch_members([dict(parent_id=0, checkpoint="/p.npz", provenance=record)], 4)]
    assert seeds("2026-12-22T00") == seeds("2026-12-22T00") != seeds("2026-12-22T06")

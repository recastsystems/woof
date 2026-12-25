"""The wofs ladder's physics arms follow the base suite (no CUDA, no download).

"Base" is the run's own suite. With the 3 km default moved to the HRRR suite (Thompson mp 28) in 3.0.8, the old
arm order gave a 10-member GFS ladder five Thompson base/lag members plus thompson-ysu, thompson-mynn, thompson-myj,
nssl2m-ysu and nssl2m-mynn: no Morrison member. A Thompson-family base now takes an order that puts a different
microphysics family on each early fill arm. A Morrison base keeps the old recipe byte for byte: the golden file
was written by d9d2e3298f (the commit before this change) from ``_morrison_recipe`` below.
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import tomllib

import pytest

REPO = Path(__file__).resolve().parents[1]
QUICKSTART = REPO / "configs" / "gfs_12km_quickstart.toml"
GOLDEN = REPO / "tests" / "data" / "wofs_morrison_recipe_d9d2e3298f.json"
NEW_ORDER = ["base", "nssl2m-mynn", "thompson-ysu", "morrison-ysu", "nssl2m-ysu", "thompson-myj",
             "morrison-myj", "wsm6-ysu", "thompson-mynn"]
OLD_ORDER = ["base", "thompson-ysu", "thompson-mynn", "thompson-myj", "nssl2m-ysu", "nssl2m-mynn",
             "morrison-myj", "wsm6-ysu"]


def _raw(mp_physics=None, sources=None):
    raw = tomllib.loads(QUICKSTART.read_text(encoding="utf-8"))
    if mp_physics is not None:
        raw["shared"]["mp_physics"] = mp_physics
    if sources is not None:
        raw["ensemble"] = {"sources": sources}
    return raw


def _write(tmp_path, raw):
    from woof.toml_document import emit_experiment_toml
    path = tmp_path / "experiment.toml"
    path.write_text(emit_experiment_toml(raw), encoding="utf-8")
    path.with_suffix(".namelist.wps").write_bytes(QUICKSTART.with_suffix(".namelist.wps").read_bytes())
    return path


def _morrison_recipe(tmp_path):
    """Everything the recipe writes for the Morrison quickstart at 10 members; old-API only (the golden writer)."""
    from woof.ensemble.wofs_recipe import PHYSICS_ARMS, WofsOptions, expand_config
    # The golden file holds the 24 h lag window and has no stochastic physics; the arms are what it pins.
    target, ladder = expand_config(_write(tmp_path, _raw()), WofsOptions(members=10, max_lag_hours=24, stochastic=False))
    table = tomllib.loads(target.read_text(encoding="utf-8"))["ensemble"]
    return {"physics_arms": json.loads(json.dumps(PHYSICS_ARMS)),
            "ladder_json": target.with_name(target.stem + ".ladder.json").read_text(encoding="utf-8"),
            "member_variants": table["member_variants"], "provenance": table["provenance"],
            "trajectories": table["trajectories"]}


def test_morrison_base_keeps_the_old_recipe_byte_for_byte(tmp_path, monkeypatch):
    # The golden file holds seeds drawn from the base seed alone. They follow the start time too since 3.1
    # (woof.ensemble.seeds.seed_root); everything else of the recipe is the file's.
    monkeypatch.setattr("woof.ensemble.seeds.seed_root", lambda base_seed, start: base_seed)
    assert _raw()["shared"]["mp_physics"] == 10
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    now = _morrison_recipe(tmp_path)
    assert [arm[0] for arm in now["physics_arms"]] == OLD_ORDER
    for key in golden:
        assert now[key] == golden[key], key
    assert now["ladder_json"].encode() == golden["ladder_json"].encode()


@pytest.mark.parametrize("mp_physics", [28, 8, 38])
def test_thompson_family_base_takes_the_order_that_keeps_morrison(mp_physics):
    from woof.ensemble.wofs_recipe import WofsOptions, ladder_for_payload, _NO_SCALAR_MIX
    ladder = ladder_for_payload(_raw(mp_physics), WofsOptions(members=10))
    assert [name for name, _ in ladder.options.arms] == NEW_ORDER
    assert dict(ladder.options.arms)["morrison-ysu"] == {
        "mp_physics": 10, "bl_pbl_physics": 1, "sf_sfclay_physics": 91, **_NO_SCALAR_MIX}
    assert [m.physics_arm for m in ladder.members] == ["base"] * 3 + NEW_ORDER[1:8]
    assert [m.rung for m in ladder.members].count("perturbation") == 7
    microphysics = {m.physics.get("mp_physics", mp_physics) for m in ladder.members}
    assert {mp_physics, 18, 10} <= microphysics
    described = ladder.describe()
    assert [row["name"] for row in described["physics_arm_set"]] == NEW_ORDER


@pytest.mark.parametrize("mp_physics", [10, 6, 18, 0])
def test_other_bases_keep_the_old_arm_set(mp_physics):
    from woof.ensemble.wofs_recipe import PHYSICS_ARMS, WofsOptions, ladder_for_payload
    ladder = ladder_for_payload(_raw(mp_physics), WofsOptions(members=10))
    assert ladder.options.arms is PHYSICS_ARMS


def test_a_domain_row_overrides_shared_and_a_named_arm_set_is_kept():
    from woof.ensemble.wofs_recipe import PHYSICS_ARMS, WofsOptions, arms_for_base, base_mp_physics
    raw = _raw(10)
    raw["domain"][0]["mp_physics"] = 28
    assert base_mp_physics(raw) == 28
    assert base_mp_physics({}) is None
    own = (("base", {}), ("wsm6-ysu", dict(PHYSICS_ARMS)["wsm6-ysu"]))
    assert arms_for_base(28, own) is own
    assert WofsOptions(arms=arms_for_base(28)).arms[3][0] == "morrison-ysu"


def test_families_road_takes_the_base_order_and_adapter_arms_still_win(monkeypatch):
    from dataclasses import replace
    from woof.ensemble import wofs_recipe
    from woof.ensemble.wofs_recipe import WofsOptions, ladder_for_payload
    ladder = ladder_for_payload(_raw(28, sources=[{"source": "gfs", "members": 10}]), WofsOptions(members=10))
    assert [m.physics_arm for m in ladder.members] == ["base"] * 3 + NEW_ORDER[1:8]
    own = (("base", {}), ("wsm6-ysu", {"mp_physics": 6}))
    import woof.source_adapters as registry
    real = registry.get_source_adapter
    monkeypatch.setattr(registry, "get_source_adapter", lambda token: (
        lambda row: replace(row, ensemble_physics_arms=own) if row.source_id == "gfs" else row)(real(token)))
    ladder = ladder_for_payload(_raw(28, sources=[{"source": "gfs", "members": 10}]), WofsOptions(members=10))
    assert {m.physics_arm for m in ladder.members} == {"base", "wsm6-ysu"}
    assert [name for name, _ in ladder.options.arms] == NEW_ORDER  # the resolved default, overridden per family
    assert wofs_recipe.PHYSICS_ARMS[1][0] == "thompson-ysu"


def test_source_init_center_road_reads_the_created_domain_suite(tmp_path, monkeypatch):
    """``woof ensemble --source gfs --init ... --center ...``: the created domain is the plain default."""
    from woof import domain_wizard
    from woof.ensemble.wofs_recipe import prepare_launch
    from woof.toml_document import emit_experiment_toml

    def created(args):
        out = Path(args.out)
        out.write_text(emit_experiment_toml(_raw(28)), encoding="utf-8")
        out.with_suffix(".namelist.wps").write_bytes(QUICKSTART.with_suffix(".namelist.wps").read_bytes())
        return 0
    monkeypatch.setattr(domain_wizard, "domain_main", created)
    args = SimpleNamespace(config=None, source="gfs", init="2026-08-20T12", center="35.5,-97.5", members=10,
                           outdir=tmp_path, command="ensemble", recipe=None, cycle=None)
    prepare_launch(args)
    ladder = json.loads(Path(args.config).with_suffix(".ladder.json").read_text(encoding="utf-8"))
    assert [row["name"] for row in ladder["physics_arm_set"]] == NEW_ORDER
    assert [row["physics_arm"] for row in ladder["members"]] == ["base"] * 3 + NEW_ORDER[1:8]
    variants = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))["ensemble"]["member_variants"]
    assert {v["physics"].get("mp_physics") for v in variants} == {None, 18, 8, 10, 6}


def test_an_authored_wofs_table_expands_and_a_refusal_leaves_no_copy(tmp_path, monkeypatch):
    """``[ensemble] recipe = "wofs"`` with a count and no roster: the loader refused the source config before
    (member_variants must contain one named record...); the expanded copy is what is loaded now."""
    from woof.ensemble import wofs_recipe
    from woof.ensemble.wofs_recipe import LadderRefusal, WofsOptions, expand_config
    raw = _raw(28)
    raw["ensemble"] = {"recipe": "wofs", "members": 10, "max_ordinary_members_per_device": 1}
    path = _write(tmp_path, raw)
    target, ladder = expand_config(path, WofsOptions(members=10))
    table = tomllib.loads(target.read_text(encoding="utf-8"))["ensemble"]
    assert table["max_ordinary_members_per_device"] == 1
    assert [v["name"] for v in table["member_variants"]][3:] == [
        f"m{n:04d}-{arm}" for n, arm in zip(range(3, 10), NEW_ORDER[1:8])]
    for written in tmp_path.glob("experiment.wofs10*"):
        written.unlink()
    import woof.source_coverage as coverage
    monkeypatch.setattr(coverage, "config_source_coverage_refusal", lambda experiment, source: "outside the source")
    with pytest.raises(LadderRefusal, match="outside the source"):
        expand_config(path, WofsOptions(members=10))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["experiment.namelist.wps", "experiment.toml"]

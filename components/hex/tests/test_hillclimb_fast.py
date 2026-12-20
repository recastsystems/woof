# SPDX-License-Identifier: Apache-2.0
"""The cached 120 km proxy has a different score, split and receipt from the 60 km bench."""

from __future__ import annotations

import json

import numpy as np
import pytest

from woof.hex.hillclimb import bench_receipt, fast, fast_data, fast_fit, ml, tools, trials
from woof.hex.hillclimb.bench_common import cases_table_sha256, write_json


def test_fair_not_empirical_crps_and_geometric_skill():
    torch = pytest.importorskip("torch")
    err = torch.tensor([[-2., 1., 2.], [3., 3., 2.]])
    # Two members bracketing truth give zero fair CRPS. Identical members give absolute error.
    torch.testing.assert_close(fast_fit.fair_crps(err), torch.tensor([0., 1., 2.]))
    with pytest.raises(ValueError, match="two members"):
        fast_fit.fair_crps(err[:1])
    ref = torch.tensor([[4., 2.], [1., 8.]])
    assert fast_fit.skill(ref, ref) == pytest.approx(0)
    assert fast_fit.skill(ref * torch.tensor([.25, 1.]), ref) == pytest.approx(50.)
    with pytest.raises(ValueError, match="positive"):
        fast_fit.skill(ref, ref * 0)


def test_budget_and_optional_tool_refusals(tmp_path):
    for name, value in (("minutes", 4), ("batch", 0), ("seed", True), ("lr", 0.), ("penalty", float("nan")),
                        ("updates", 0), ("precision", "int8"), ("compile", "yes")):
        with pytest.raises(ValueError):
            fast.validate({**fast.DEFAULTS, name: value})
    result = tools.call("fast", {"action": "run", "cache": str(tmp_path), "out": "unused", "minutes": 20})
    assert result["isError"] and "5 or 15" in str(result)
    assert trials.action({"store": tmp_path, "action": "list"}) == {"trials": []}


def test_resealed_held_out_source_and_extra_observations_refused():
    m = {"schema": ml.SCHEMA, "architecture": ml.COLUMN, "autograd": "trajectory",
         "cases_sha256": cases_table_sha256(), **fast_data.training_provenance(), "weights_file": "weights.npz",
         "weights_sha256": "8"*64, "caps": ml.COLUMN_CAPS}
    ml.check_manifest(ml.seal_manifest(m))
    assert set(m["training_cases"]).isdisjoint(fast_data.VALID)
    for key, value in (("training_cases", list(fast_data.VALID)), ("autograd", "v0"),
                       ("windows", [{**m["windows"][0], "begin_utc": "2025-01-06T00:00Z"}]),
                       ("sources", m["sources"] + [{"kind": "observations", "sha256": "1"*64}]),
                       ("sources", [{**row, "sha256": "3"*64} for row in m["sources"]])):
        with pytest.raises(ValueError, match="pinned|trajectory"):
            ml.check_manifest(ml.seal_manifest({**m, key: value}))


def test_regridding_wrap_and_poles():
    lat, lon = np.array([-90., 90., 0., 0.]), np.array([0., 0., 359.25, 360.])
    field = np.arange(121)[:, None] + np.arange(240)[None, :]
    np.testing.assert_allclose(fast_data._regrid(lat, lon)(field), [0., 120., 179.5, 60.])


def test_cache_pins_and_separate_trial_receipts(tmp_path):
    doc = {"format": fast_data.FORMAT, "source_sha256": fast_data.SOURCE, "train": list(fast_data.TRAIN),
           "held_out": list(fast_data.VALID)}
    write_json(tmp_path / "data.json", doc)
    (tmp_path / (doc["train"][0] + ".npz")).write_bytes(b"altered")
    with pytest.raises(ValueError, match="pinned"):
        fast_data.load(tmp_path, "train")
    r = bench_receipt.seal({"schema": fast.SCHEMA, "recipe_id": "r-abc", "cache": fast_data.PINS,
                            "score": {"skill": 3.}, "wall_s": 10., "budget_s": 300, "updates": 10})
    path = tmp_path / "fast" / (r["receipt_sha256"] + ".json")
    write_json(path, r)
    regular = [{"trial": "r-abc.xyz", "cases": ["one"], "composite": -.2}, {"trial": "r-def.xyz"}]
    row = fast.leaderboard(tmp_path, regular)[0]
    assert row["fast_skill"] == 3. and row["regular_dev"] == regular[:1]
    assert not trials.inventory(tmp_path)
    path.write_text(json.dumps({**r, "score": {"skill": 4.}}))
    with pytest.raises(ValueError, match="changed"):
        fast.leaderboard(tmp_path, regular)


def test_ensemble_gradient_and_rate_projection(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("woof.hex.torch_bridge.fast_columns")
    from woof.hex.torch_bridge.column_tendency import ColumnPhysicsCorrector
    model = ColumnPhysicsCorrector()
    x = torch.randn(2, 47, 31)
    p = torch.zeros(2, 10, 47)
    p[:, 2] = 1.
    hours = torch.tensor([6., 12., 24.]).view(1, 3, 1, 1)
    dx = fast_fit.response(model, x, p, hours, "fp32")
    assert dx.shape == (2, 3, 2, 47)
    torch.testing.assert_close(dx[:, 2], 4. * dx[:, 0])
    loss = fast_fit.fair_crps(torch.stack((dx + 1., dx + 2.))).mean()
    loss.backward()
    for head in (model.head_th, model.head_qv):
        assert head.weight.grad[2].abs().max() > 0
        assert head.weight.grad[3].abs().max() == 0


def test_manual_commands_parse_and_example_is_a_settable_move():
    from pathlib import Path
    import re
    import shlex
    from woof.hex.cli import build_parser
    from woof.hex.hillclimb import recipe

    root = Path(__file__).resolve().parents[1]
    guide = (root / "docs/manual/hillclimb.md").read_text(encoding="utf-8")
    parser = build_parser()
    examples = re.findall(r"^woof hex hillclimb .+$", guide, re.MULTILINE)
    assert any("train " in line and "--plan" in line for line in examples)
    for command in examples:
        parser.parse_args(shlex.split(command)[2:])   # the words after `woof hex`
    example = json.loads(guide.split("```json")[1].split("```")[0])
    assert recipe.load(example).options == {"mult.qv": 1.05}


def test_sweep_restarts_from_one_seed_and_rejects_duplicate_or_unbounded_trials():
    configurations = fast.candidates([{"lr": .001}, {"lr": .002}], 5, 43)
    assert [c["seed"] for c in configurations] == [43, 43]
    for bad in ([], [{}, {"lr": .001}], [{"minutes": 15}], [{"seed": 99}], [{"bogus": 2}], [{"batch": 40}]):
        with pytest.raises(ValueError):
            fast.candidates(bad, 5, 43)


def test_sweep_stages_once_and_stops_at_the_shared_cutoff(tmp_path, monkeypatch):
    calls, loaded = [], []
    def load(cache, split, device):
        loaded.append(split)
        return object()
    def fit(spec, device, *, batches, deadline):
        calls.append((spec["seed"], deadline, batches))
        return {"updates": spec["updates"] if len(calls) == 1 else 3}
    monkeypatch.setattr(fast_fit, "_batch", load)
    monkeypatch.setattr(fast_fit, "fit", fit)
    spec = {"cache": "cache", "out": str(tmp_path), "minutes": 5, "proposal_sha256": "3"*64,
            "candidates": fast.candidates([{"lr": x} for x in (.01, .02, .03)], 5, 42)}
    report = fast_fit.fit_many(spec, device="cpu")
    assert report["finished"] == [1, 2]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert loaded == ["train", "held_out"]
    assert not (tmp_path / "move-03").exists()


def test_sweep_ranks_complete_trials_and_retains_partial_records(tmp_path, monkeypatch):
    write_json(tmp_path / "data.json", {})
    def launch(out, minutes):
        for i in (1, 2, 3):
            write_json(out / f"move-{i:02d}/result.json", {"updates": 512 if i < 3 else 10, "index": i})
        return {"finished": [1, 2, 3], "budget_s": minutes * 60}
    def record(folder, config, result, store, root):
        return {"recipe_id": folder.name, "receipt_sha256": "1"*64, "score": {"skill": result["index"]}}
    monkeypatch.setattr(fast, "_launch", launch)
    monkeypatch.setattr(fast, "_record", record)
    result = fast.sweep(tmp_path, tmp_path / "run", [{"lr": x} for x in (.01, .02, .03)])
    assert result["best"] == "move-02" and len(result["ranking"]) == 2
    assert bench_receipt.check_seal(result)

# SPDX-License-Identifier: Apache-2.0
"""ML track invariants. No test forecast or observation is opened by these checks."""


import numpy as np
import pytest

from woof.hex.hillclimb import bench, bench_receipt, edit_spec, ml, ml_runtime, recipe, tools, train
from woof.hex.hillclimb.bench_common import BenchError, all_cases, cases_table_sha256, sha256_file, write_json

CASE = "c-2025010600"


def write_model(directory):
    directory.mkdir()
    weights = directory / "weights.npz"
    shapes = {"fc1": (64, 31), "fc2": (64, 64), "ln1": (64,), "ln2": (64,),
              "head_th": (10, 64), "head_qv": (10, 64)}
    arrays = {k + "." + suffix: np.zeros(shape if suffix == "weight" else shape[:1], np.float32)
              for k, shape in shapes.items() for suffix in ("weight", "bias")}
    arrays["head_th.bias"][:] = 1
    np.savez(weights, schema="gpuwm.column-tendency/v1", **arrays)
    m = {"schema": ml.SCHEMA, "cases_sha256": cases_table_sha256(), "architecture": ml.COLUMN,
         "weights_file": "weights.npz", "weights_sha256": sha256_file(weights), "caps": ml.COLUMN_CAPS,
         "training_cases": [CASE], "autograd": "v0",
         "windows": [{"case": CASE, "begin_utc": "2025-01-06T00:00Z", "end_utc": "2025-01-06T00:06Z"}],
         "sources": [{"kind": "frozen-start", "case": CASE, "sha256": ml.start_hash(CASE)}]}
    write_json(directory / "manifest.json", ml.seal_manifest(m))
    return m


def model_recipe(m):
    return recipe.load({"options": {"ml.weights": m["weights_sha256"], "ml.architecture": ml.COLUMN,
                                    "ml.scale": .25, "mult.qv": 1.05}})


def test_registration_and_mixed_recipe(tmp_path, monkeypatch):
    m = write_model(tmp_path / "artifact")
    r = model_recipe(m)
    monkeypatch.setenv("WOOF_HEX_HILLCLIMB_ROOT", str(tmp_path))
    assert r.track == "ml" and r.apply()["env"]["WOOF_HEX_TENDENCY_MULTIPLIERS"] == "qv=1.05"
    assert r.apply()["ml"]["weights"] == m["weights_sha256"]
    with pytest.raises(ValueError, match="missing local"):
        bench.run_cases(r, CASE, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    assert tools.call("register_model", {"directory": str(tmp_path / "artifact")})["structuredContent"]["caps"]
    ml.register_artifact(tmp_path / "artifact")
    spec = {"schema": edit_spec.SCHEMA_ID, "base": {"cycle": "2025-01-06T00"},
            "members": [{"name": "trained", "edits": [], "recipe": r.to_json()}]}
    assert edit_spec.check_spec(spec)["members"][0]["recipe"]["options"]["mult.qv"] == 1.05
    path, manifest = ml.resolve(r.apply()["ml"])
    assert path.name == m["weights_sha256"]
    assert ml.binding(r.apply()["ml"])["manifest_sha256"] == manifest["manifest_sha256"]
    (path / "weights.npz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="weights missing"):
        ml.resolve(r.apply()["ml"])
    with pytest.raises(edit_spec.EditRefusal, match="weights missing"):
        edit_spec.check_spec(spec)


def test_manifest_failures_even_when_resealed(tmp_path):
    m = write_model(tmp_path / "model")
    locked = next(c["id"] for c in all_cases() if c["split"] != "dev")
    for key, value, reason in [
            ("training_cases", [locked], "locked"), ("windows", [], "windows"), ("sources", [], "sources"),
            ("windows", [{**m["windows"][0], "case": locked}], "declared dev"),
            ("weights_file", "../weights.npz", "wrong weights"),
            ("windows", [{**m["windows"][0], "end_utc": "2025-01-16T12:00Z"}], "outside"),
            ("sources", [{**m["sources"][0], "sha256": "a"*64}], "frozen dev start"),
            ("sources", [{**m["sources"][0], "kind": "increment"}], "provenance")]:
        with pytest.raises(ValueError, match=reason):
            ml.check_manifest(ml.seal_manifest({**m, key: value}))
    obs = {"kind": "observations", "dataset": "station", "sha256": "c"*64,
           "begin_utc": "2025-01-07T11:00Z", "end_utc": "2025-01-07T13:00Z"}
    with pytest.raises(ValueError, match="overlap"):
        ml.check_manifest(ml.seal_manifest({**m, "sources": [*m["sources"], obs]}))
    obs.update(begin_utc="2020-01-01T00:00Z", end_utc="2020-02-01T00:00Z")
    ml.check_manifest(ml.seal_manifest({**m, "sources": [*m["sources"], obs]}))
    with pytest.raises(ValueError, match="seal"):
        ml.check_manifest({**ml.seal_manifest(m), "autograd": "v1"})


def test_no_untracked_input_and_named_ranges(tmp_path):
    for bad in ({"ml.weights": "outside.pt"}, {"ml.scale": .5}, {"ml.cap_theta": 1.0},
                {"env.WOOF_HEX_EXTERNAL_TENDENCY": "rates.npz"}, {"ml.form": "other"}):
        with pytest.raises(ValueError):
            recipe.load({"options": bad})
    with pytest.raises(BenchError, match="locked"):
        train.train("test", tmp_path / "never", plan=True)
    assert not (tmp_path / "never").exists()
    with pytest.raises(ValueError, match="positive"):
        train.train(CASE, tmp_path, steps=0, plan=True)


def test_column_layout_scale_and_caps(tmp_path):
    write_model(tmp_path / "model")
    arrays = ml_runtime.column_arrays(tmp_path / "model/weights.npz")
    x = np.ones((36, 31), np.float32)
    a = ml_runtime.column_rates(np, x, arrays, 55, ml.COLUMN_CAPS, .5)
    assert a["theta"].shape == (55, len(x))
    assert np.allclose(a["theta"][:10], .5 * np.tanh(1) * ml.COLUMN_CAPS["theta"], atol=1.e-10)
    assert not a["qv"].any() and not a["theta"][10:].any()
    b = ml_runtime.column_rates(np, x, arrays, 55, ml.COLUMN_CAPS, 10.)
    assert b["theta"].max() == pytest.approx(ml.COLUMN_CAPS["theta"])


def test_ml_evidence_is_required_and_sealed(tmp_path):
    m = write_model(tmp_path / "m")
    r = model_recipe(m)
    ml.register_artifact(tmp_path / "m", tmp_path)
    bound = ml.binding(r.apply()["ml"], tmp_path)
    row = {"case": CASE, "recipe_id": r.recipe_id, "forecast_seconds": 2., "card": {"class": "test-card"}}
    args = (r, {CASE: tmp_path}, {"scorer": "v"}, 2, tmp_path / "receipt.json")
    write_json(tmp_path / "case-run.json", row)
    with pytest.raises(BenchError, match="ML evidence"):
        bench.write_receipt(*args, packages_used={"test": True})
    row["ml"] = {"binding": bound, "applied": {"weights_sha256": m["weights_sha256"],
                    "manifest_sha256": bound["manifest_sha256"], "first_step_max_abs": {"theta": 1.e-5, "qv": 0}}}
    write_json(tmp_path / "case-run.json", row)
    receipt = bench.write_receipt(*args, packages_used={"test": True})
    assert receipt["ml"]["weights_sha256"] == m["weights_sha256"] and bench_receipt.check_seal(receipt)
    receipt["ml"]["scale"] = 10.
    assert not bench_receipt.check_seal(receipt)


def test_bridge_state_and_boundary_wiring():
    class Map:
        def to_hex(self, frame, background, *, member, fraction):
            return background + (frame[member] - background) * fraction

    r = recipe.load({"options": {"ml.form": "ai-boundary", "ml.state_fraction": .25}})
    assert r.map_state(Map(), [4., 8.], 0., member=1) == 2.
    assert r.map_boundaries(Map(), [(0, [4.]), (360, [8.])], 0.) == [(0, 1.), (360, 2.)]
    with pytest.raises(ValueError, match="increase"):
        r.map_boundaries(Map(), [(0, [4.]), (0, [8.])], 0.)
    with pytest.raises(ValueError, match="unverified"):
        ml.resolve(r.apply()["ml"])


def test_batch_protection_before_any_forecast(tmp_path, monkeypatch):
    monkeypatch.delenv("WOOF_HEX_HILLCLIMB_POOL", raising=False)
    with pytest.raises(BenchError, match="forecast pool"):
        bench.run_cases("default", CASE, tmp_path / "trial", workers=2)
    with pytest.raises(BenchError, match="repeated case"):
        bench.run_cases("default", CASE + "," + CASE, tmp_path / "trial")
    assert not (tmp_path / "trial").exists()


def test_manifest_uses_the_available_published_pin_for_every_dev_start():
    from woof.hex.hillclimb.bench_common import select_cases
    for c in select_cases("dev"):
        key, digest = ml.start_pin(c["id"])
        assert key in ("init_sha256", "init_content_sha256") and ml.HASH.fullmatch(digest)


def test_wrong_network_pullback_is_detected():
    torch = pytest.importorskip("torch")
    from woof.hex.torch_bridge.column_tendency import ColumnPhysicsCorrector
    model = ColumnPhysicsCorrector()
    x = torch.linspace(-1., 1., 64 * 31).reshape(64, 31)
    rates = train._rates(model, x, 55, ml.COLUMN_CAPS)
    for t in rates.values():
        t.retain_grad()
    (rates["theta"][:10].square().mean() * 1.e12).add(
        rates["qv"][:10].square().mean() * 1.e18).backward()
    norm = sum(float(p.grad.double().square().sum()) for p in model.parameters()) ** .5
    assert train._network_check(model, x, 55, ml.COLUMN_CAPS, rates, norm)["size_pass"]
    for p in model.parameters():
        p.grad.neg_()
    wrong = train._network_check(model, x, 55, ml.COLUMN_CAPS, rates, norm)
    assert wrong["sign_pass"] is False and wrong["size_pass"] is False


def test_preflight_can_only_make_a_fresh_dev_receipt(tmp_path, monkeypatch):
    from types import SimpleNamespace
    calls = []

    def run(recipe, cases, out, **kwargs):
        calls.append((cases, kwargs["allow_test"]))
        out.mkdir()
        return out

    def score(out, root, final):
        assert not final
        return {"scores": {"composite": -.1}}

    monkeypatch.setattr(bench, "run_cases", run)
    monkeypatch.setattr(bench, "score_run", score)
    args = SimpleNamespace(root=tmp_path, preflight=CASE, recipe="default", out=tmp_path / "run",
                           workers=1, keep_output=False)
    assert bench._cmd_submit(args) == 0 and calls == [(CASE, False)]
    assert not (tmp_path / "submissions").exists()
    (args.out / "old").touch()
    with pytest.raises(BenchError, match="fresh"):
        bench._cmd_submit(args)
    args.preflight = "test"
    with pytest.raises(BenchError, match="locked"):
        bench._cmd_submit(args)
    assert calls == [(CASE, False)]


def test_manifest_and_recipe_enforce_the_same_caps(tmp_path):
    m = write_model(tmp_path / "model")
    for channel, limit in ml.LIMITS.items():
        assert ml.option_rows()["ml.cap_" + channel]["range"] == [0., limit]
        if channel not in ml.COLUMN_CAPS:
            continue
        for cap in (0., limit):
            ml.check_manifest(ml.seal_manifest({**m, "caps": {**m["caps"], channel: cap}}))
        for bad in (True, -limit, limit * 1.001):
            with pytest.raises(ValueError, match="training manifest: ml.cap_" + channel):
                ml.check_manifest(ml.seal_manifest({**m, "caps": {**m["caps"], channel: bad}}))
            with pytest.raises(ValueError, match="recipe: ml.cap_" + channel):
                ml.check_options({"cap_" + channel: bad})


@pytest.mark.parametrize("duration, expected", [(0, 0), (1, 1), (4, 0), (5, 0)])
def test_correction_expires_inside_native_training_window(duration, expected):
    def record(window, steps, *, rates, fields, rate_steps=0):
        assert window == "native" and steps == 4
        assert fields == ("rho", "rho_theta", "scalars")
        assert rates is supplied
        return rate_steps
    supplied = {"theta": object(), "qv": object()}
    assert train._record(record, "native", 4, supplied, duration) == expected


def test_column_runtime_loads_only_the_requested_soname(monkeypatch, tmp_path):
    import ctypes
    import importlib
    from importlib import metadata
    from pathlib import PurePosixPath
    import sys
    from types import SimpleNamespace

    monkeypatch.setattr(sys, "platform", "linux")
    names = ["nvidia/cublas/lib/libcublas.so.13", "nvidia/cublas/lib/libcublas.so.12"]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    dist = SimpleNamespace(files=list(map(PurePosixPath, names)), locate_file=lambda f: tmp_path / f)
    loaded = []
    def attempt(name):
        assert name == "cupy_backends.cuda.libs.cublas"
        if not loaded:
            raise ImportError("libcublas.so.12: cannot open shared object file")
    with monkeypatch.context() as patch:
        patch.setattr(importlib, "import_module", attempt)
        patch.setattr(metadata, "distribution", lambda key: dist)
        patch.setattr(ctypes, "CDLL", lambda path: loaded.append(path) or "handle")
        assert ml_runtime._column_blas() == "handle"
        assert loaded == [str(tmp_path / names[1])]
        assert ml_runtime._column_blas() is None
        loaded.clear()
        dist.files = []
        with pytest.raises(ImportError, match="column correction requires libcublas.so.12"):
            ml_runtime._column_blas()
        def unrelated(name):
            raise ImportError("other library")
        patch.setattr(importlib, "import_module", unrelated)
        with pytest.raises(ImportError, match="other library"):
            ml_runtime._column_blas()

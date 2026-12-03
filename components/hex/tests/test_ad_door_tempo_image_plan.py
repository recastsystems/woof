# SPDX-License-Identifier: Apache-2.0
"""A plan that runs TEMPO's PBL subgrid radii gets the F08 image without a word, or the door says what to pass.

THE BREAKAGE: on a compute capability 12.0 card, adjoint-test --row hrrrv5-q12.96.2890.n40.60w91.30 --init INIT
--steps 15 recorded and sealed its plan and then stopped in its first window at step 15 on the runner's line "ml_bl
set, bl present, radii launch: the PBL subgrid-radii path is not in this TEMPO image (no g_tempo_bl)". NOAA's hrrrv5
deck sets config_tempo_ml_for_bl_nc, so a fresh recording's radii launch (step 15 at 12 km) takes a path the row's
shipped taped image does not hold; the F08 image does, behind --tempo-image f08, a word the runner's line does not
name. Its build script (tree/ad/phys/tempo/f08img/make.sh) also refused to start: it pinned the sha256 of
split2.main.cu as it was before one comment line of that file was reworded (2026-12-02).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import types
from pathlib import Path

import pytest

from woof.hex import ad_doors as d
from woof.hex import ad_plan_facts as facts

TREE = Path(__file__).resolve().parents[1]
F08IMG = TREE / "ad" / "phys" / "tempo" / "f08img"
ROW = "hrrrv5-q12.96.2890.n40.60w91.30"
RUNNER_LINE = "ml_bl set, bl present, radii launch: the PBL subgrid-radii path is not in this TEMPO image (no g_tempo_bl)"


def _scalar(value: int, size: int = 4) -> dict:
    return {"kind": "bytes", "bytes_hex": int(value).to_bytes(size, "little").hex()}


def _launch(bl: bool, ml_bl: int, radii: int) -> dict:
    """A recorded tempo_warp_steps launch as plan.json holds it: 21 arguments; 5 = bl, 11 = ml_bl, 20 = radii."""
    args = [_scalar(0) for _ in range(21)]
    args[5] = {"kind": "device", "target": {"allocation": 386, "offset": 17719808}} if bl else _scalar(0, 8)
    args[11], args[20] = _scalar(ml_bl), _scalar(radii)
    return {"kind": "kernel", "function": "tempo_warp_steps", "arguments": args}


def _doc(steps: dict) -> dict:
    other = {"kind": "kernel", "function": "tempo_precip", "arguments": [_scalar(1) for _ in range(9)]}
    return {"blocks": {f"step_{n:02d}": [other, _launch(*words), other] for n, words in steps.items()},
            "allocations": [], "physics": {"dt_seconds": 60, "state_xtime": "2024-05-21_15:00:00"}}


# NOAA's 12 km window as its recording holds it: launches 1 to 14 pass no bl and are not radii launches, launch 15 is
NOAA_12KM = {**{n: (False, 1, 0) for n in range(1, 15)}, 15: (True, 1, 1), 16: (False, 1, 0)}


def test_the_fact_is_the_runners_own_test():
    """All three of ml_bl, bl present and a radii launch (tempo_adw.rs); any one missing is not the path."""
    doc = _doc({11: (False, 1, 1), 12: (True, 0, 1), 13: (True, 1, 0), 14: (False, 1, 0), 15: (True, 1, 1)})
    assert facts.tempo_pbl_radii_steps(doc) == [15]
    assert facts.tempo_pbl_radii_steps(_doc(NOAA_12KM)) == [15]
    assert facts.tempo_pbl_radii_steps(_doc({n: (True, 0, 1) for n in range(1, 16)})) == []   # a deck without ml_bl
    assert facts.tempo_pbl_radii_steps({}) == []


def test_the_plan_keeps_the_fact(tmp_path, monkeypatch):
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "plan.json").write_text(json.dumps(_doc(NOAA_12KM)))
    monkeypatch.setenv(facts.FACTS_ENV, str(tmp_path / "facts"))
    assert facts.plan_facts(plan).tempo_pbl_radii_steps() == [15]
    facts._MEMO.clear()   # another command: the fact comes from the kept file
    again = facts.plan_facts(plan)
    assert again.tempo_pbl_radii_steps() == [15]
    assert again.how == "kept"


def _ctx(tmp_path, monkeypatch, steps=15, radii_steps=(15,), image=b"shipped image", f08=None, how=None):
    root = tmp_path / "root"
    (root / "latest" / "aux").mkdir(parents=True)
    shipped = root / "latest" / "aux" / "split2.cubin"
    shipped.write_bytes(image)
    if f08 is not None:
        (root / "latest" / "aux" / "split2-f08.cubin").write_bytes(f08)
    monkeypatch.delenv(d.TEMPO_F08_ENV, raising=False)
    monkeypatch.setattr(d, "_plan_facts", lambda plan: types.SimpleNamespace(
        tempo_pbl_radii_steps=lambda: list(radii_steps)))
    return types.SimpleNamespace(assets={"tempo_cubin": shipped, "kernels": root / "k"}, root=root, steps=steps,
                                 plan=tmp_path / "plan", row_name=ROW,
                                 plan_how=how or f"recorded from {tmp_path / 'init.nc'} (python -m woof.hex.ad.record record)")


F08 = b"\x7fELF an image with the path\0g_tempo_bl\0"


def test_the_f08_image_in_the_asset_root_is_taken_without_the_word(tmp_path, monkeypatch, capsys):
    ctx = _ctx(tmp_path, monkeypatch, f08=F08)
    monkeypatch.setitem(d.TEMPO_IMAGES, "f08", hashlib.sha256(F08).hexdigest())
    d.tempo_image_for_plan(ctx, types.SimpleNamespace(tempo_image="shipped"))
    assert ctx.assets["tempo_cubin"] == ctx.root / "latest" / "aux" / "split2-f08.cubin"
    assert ctx.assets["kernels"] == ctx.root / "k"
    said = capsys.readouterr().out
    assert "TEMPO taped image: f08" in said and "without the word" in said and "step 15" in said


def test_the_f08_file_named_in_the_environment_is_taken(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    built = tmp_path / "built" / "split2-f08.cubin"
    built.parent.mkdir()
    built.write_bytes(F08)
    monkeypatch.setenv(d.TEMPO_F08_ENV, str(built))
    monkeypatch.setitem(d.TEMPO_IMAGES, "f08", hashlib.sha256(F08).hexdigest())
    d.tempo_image_for_plan(ctx, types.SimpleNamespace(tempo_image="shipped"))
    assert ctx.assets["tempo_cubin"] == built


def test_without_the_file_the_door_says_what_to_pass_before_any_window(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    with pytest.raises(d.AdDoorError) as said:
        d.tempo_image_for_plan(ctx, types.SimpleNamespace(tempo_image="shipped"))
    text = str(said.value)
    for word in ("--tempo-image f08", d.TEMPO_F08_ENV, str(ctx.root / "latest" / "aux" / "split2-f08.cubin"),
                 d.TEMPO_IMAGES["f08"], "tree/ad/phys/tempo/f08img/make.sh", "step 15", "--steps 14",
                 f"--plan {ctx.plan}", "No window ran"):
        assert word in text, word


def test_a_file_that_is_not_the_pinned_build_is_not_taken(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch, f08=F08 + b"another build")
    monkeypatch.setitem(d.TEMPO_IMAGES, "f08", hashlib.sha256(F08).hexdigest())
    with pytest.raises(d.AdDoorError, match="--tempo-image f08"):
        d.tempo_image_for_plan(ctx, types.SimpleNamespace(tempo_image="shipped"))
    assert ctx.assets["tempo_cubin"].name == "split2.cubin"


def test_a_given_plan_is_not_called_recorded(tmp_path, monkeypatch):
    for how in ("given (--plan)", "the row's example plan (plans/x)"):
        ctx = _ctx(tmp_path / how[:5].strip(), monkeypatch, how=how)
        with pytest.raises(d.AdDoorError) as said:
            d.tempo_image_for_plan(ctx, types.SimpleNamespace(tempo_image="shipped"))
        assert "recorded is kept" not in str(said.value)


@pytest.mark.parametrize("case", ["window ends before the launch", "plan without the path", "row image holds the path",
                                  "the word is given", "row without a taped image"])
def test_every_other_window_runs_as_before(tmp_path, monkeypatch, case):
    """No file is asked for and no asset moves: the shipped image's numbers stay."""
    kw = {"window ends before the launch": {"steps": 14}, "plan without the path": {"radii_steps": ()},
          "row image holds the path": {"image": F08}}.get(case, {})
    ctx = _ctx(tmp_path, monkeypatch, **kw)
    if case == "row without a taped image":
        del ctx.assets["tempo_cubin"]
    before = dict(ctx.assets)
    d.tempo_image_for_plan(ctx, types.SimpleNamespace(tempo_image="f08" if case == "the word is given" else "shipped"))
    assert ctx.assets == before


def test_the_runners_refusal_names_the_door_word(tmp_path, monkeypatch):
    """A window that still meets the runner's refusal (a plan whose launches the door could not read) is told the word."""
    for name in ("refuse_no_local_gpu", "refuse_hidden_card"):
        monkeypatch.setattr(d, name, lambda *a, **k: None)
    monkeypatch.setattr(d, "refuse_runner_without_plan_rules", lambda *a, **k: None)
    monkeypatch.setattr(d, "refuse_planted_env", lambda *a, **k: None)
    plan = tmp_path / "plan"
    plan.mkdir()
    argv = [sys.executable, "-c", f"import sys; sys.stderr.write({RUNNER_LINE!r} + chr(10)); sys.exit(1)"]
    with pytest.raises(d.AdDoorError) as said:
        d.run_window(argv, {}, plan, tmp_path / "out" / "window", "0")
    text = str(said.value)
    assert RUNNER_LINE in text
    assert "--tempo-image f08" in text and d.TEMPO_F08_ENV in text and "--steps" in text


def test_the_build_script_pins_the_source_the_tree_holds():
    """make.sh checks split2.main.cu against a sha256 before it builds: the pin is the tracked file's."""
    if not F08IMG.is_dir():
        pytest.skip("the image sources are not in this tree (an installed package)")
    source = hashlib.sha256((F08IMG / "split2.main.cu").read_bytes()).hexdigest()
    pins = re.findall(r'echo "([0-9a-f]{64})  \$here/split2\.main\.cu" \| sha256sum -c -',
                      (F08IMG / "make.sh").read_text())
    assert pins == [source]
    assert source in (F08IMG / "README.md").read_text()

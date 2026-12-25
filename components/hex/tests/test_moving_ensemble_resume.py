"""A storm-following ensemble that lost its machine goes on with --resume: passed members kept, the others continued."""
import json
from pathlib import Path

import pytest

from woof.hex.cli import build_parser

from test_moving_ensemble import prepared  # noqa: F401 - the fixture


@pytest.fixture(autouse=True)
def _every_card_is_visible(monkeypatch):
    """The doors here name card 3; a card lease shows the tests one card, and --devices indexes the visible ones."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def run_door(tmp_path, monkeypatch, case, stage, *words, outcome):
    from woof.hex import moving_members as mm

    launched = []

    class Proc:
        pid = 0

        def __init__(self, command, **kwargs):
            out = Path(command[command.index("--out") + 1])
            launched.append((out.parent.name, "--resume" in command))
            out.mkdir(parents=True, exist_ok=True)
            passed = outcome(out.parent.name)
            state = dict(segments=[], frames=[dict(model_seconds=0, fix=dict(ok=True, lat=13., lon=128.,
                                                                               mslp_min_hpa=990., vmax10_ms=30.))])
            if passed:
                state["summary"] = dict(status="passed")
            (out / "controller.json").write_text(json.dumps(state))
            self.code = 0 if passed else -9

        def wait(self, timeout=None):
            return self.code

    monkeypatch.setattr(mm.subprocess, "Popen", Proc)
    monkeypatch.setattr(mm, "render_moving_tracks", lambda *a: "track.png")
    monkeypatch.setattr(mm, "plot_moving_ensemble", lambda *a: "chart.png")
    monkeypatch.setattr("woof.hex.global_ensemble._cli", lambda argv, log, env: 0)
    args = build_parser().parse_args(["moving-ensemble", "--out", str(tmp_path / "out"), "--hours", "1",
                                      "--devices", "3", "--case", str(case), "--casedir", str(stage), "--count", "2",
                                      "--skip", "ensemble-products", *words])
    code = mm.run_moving_ensemble(args)
    return code, json.loads((tmp_path / "out" / "ensemble-receipt.json").read_text()), launched


def test_a_resumed_ensemble_keeps_its_passed_members_and_continues_the_others(prepared, tmp_path, monkeypatch):
    case, stage = prepared
    first = {}
    code, receipt, launched = run_door(tmp_path, monkeypatch, case, stage,
                                       outcome=lambda name: first.setdefault("passed", name) == name)
    assert code == 1 and [r["status"] for r in receipt["members"]] == ["passed", "failed"]
    done, lost = (r["id"] for r in receipt["members"])
    code, receipt, launched = run_door(tmp_path, monkeypatch, case, stage, "--resume", outcome=lambda name: True)
    assert code == 0 and receipt["status"] == "passed"
    assert launched == [(lost, True)], "the passed member is kept; the other goes on from its controller's state"
    assert receipt["resumed"]["kept"] == [done]
    assert next(r for r in receipt["members"] if r["id"] == done)["kept_from_earlier_attempt"] is True


def test_without_resume_the_folder_is_still_refused(prepared, tmp_path, monkeypatch):
    import pytest
    case, stage = prepared
    run_door(tmp_path, monkeypatch, case, stage, outcome=lambda name: True)
    with pytest.raises(FileExistsError):
        run_door(tmp_path, monkeypatch, case, stage, outcome=lambda name: True)


def test_a_member_begun_without_a_controller_state_runs_from_its_start(prepared, tmp_path, monkeypatch):
    case, stage = prepared
    run_door(tmp_path, monkeypatch, case, stage, outcome=lambda name: False)
    receipt = json.loads((tmp_path / "out" / "ensemble-receipt.json").read_text())
    member = receipt["members"][1]["id"]
    (tmp_path / "out" / member / "run" / "controller.json").unlink()
    code, receipt, launched = run_door(tmp_path, monkeypatch, case, stage, "--resume", outcome=lambda name: True)
    assert code == 0
    assert (member, False) in launched and (receipt["members"][0]["id"], True) in launched
    assert any(p.name.startswith("run.unstarted-") for p in (tmp_path / "out" / member).iterdir())

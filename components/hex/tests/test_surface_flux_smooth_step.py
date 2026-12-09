"""Keep the optimizer's same-weight gradient and independent ordinary scores bound to their cases."""
import importlib.util
from pathlib import Path
import pytest

from woof.hex.torch_bridge.training import smooth_step as step


def test_step_and_scores():
    base = dict(weights=[0., 0.], replay_diff=0, replay_equal=20, loss=1.5, gradient=[1., 0.],
                plan_sha256="plan", init_sha256="init", t_count=4, td_count=3)
    rows = {"a": base, "b": base | {"gradient": [0., 2.]}}
    captures = {d: dict(r, mode="capture", manifest_sha256="tape") for d,r in rows.items()}
    proposal = step.proposal(rows, radius=.025, scale=.5, captures=captures)
    assert proposal["weights"] == pytest.approx([-.00625, -.0125])
    assert proposal["predicted_change"] < 0
    check = dict(base, weights=proposal["weights"], mode="replay", manifest_sha256="tape", loss=1.48)
    assert step.score(proposal, {"a": check, "b": check}, "replay") == 1.48
    with pytest.raises(ValueError, match="mode"):
        step.score(proposal, {"a": check, "b": check}, "ordinary")
    with pytest.raises(ValueError, match="full station loss"):
        step.proposal({"a": base,"b": base | {"station_mask_sha256":"subset"}}, .025, 1)
    with pytest.raises(ValueError, match="decision tape"):
        step.score(proposal, {"a": check, "b": check | {"manifest_sha256": "other"}}, "replay")
    with pytest.raises(ValueError, match="native center"):
        step.proposal(rows, .025, .5, captures | {"a": captures["a"] | {"weights": [1., 0.]}})

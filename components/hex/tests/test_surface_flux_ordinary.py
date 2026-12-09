"""Only a strict reduction in ordinary forecast loss admits surface-flux weights."""
from pathlib import Path
import sys

import pytest

from woof.hex.torch_bridge.training.ordinary_step import judge, propose


def test_ordinary_acceptance_and_halving_limit():
    row=dict(weights=[0,0], replay_equal=20, replay_diff=0, loss=1., gradient=[1.,0.],
             plan_sha256="plan", init_sha256="init", t_count=3, td_count=2, station_rows_sha256="rows")
    inputs={"a":row, "b":row | {"gradient":[0.,2.]}}
    center={k:r | {"mode":"ordinary","loss":1.001} for k,r in inputs.items()}
    trial=propose(inputs,.025,3,center)
    assert trial["native_base_loss"]==1. and trial["base_loss"]==1.001
    assert trial["weights"]==pytest.approx([-.0015625,-.003125])
    fc=dict(weights=trial["weights"], mode="ordinary", loss=.99999, init_sha256="init",t_count=3,
            td_count=2,station_rows_sha256="rows")
    assert judge(trial,{k:fc for k in inputs})["accepted"]
    assert judge(trial,{k:fc | {"loss":1.0005} for k in inputs})["accepted"]
    assert judge(trial,{k:fc | {"loss":1.001} for k in inputs})["stop"]
    with pytest.raises(ValueError, match="mode"):
        judge(trial,{k:fc | {"mode":"replay"} for k in inputs})
    with pytest.raises(ValueError, match="observations"):
        judge(trial,{k:fc | {"station_rows_sha256":"other"} for k in inputs})

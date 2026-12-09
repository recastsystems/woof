"""A cloud-onset adjoint requires the actual physical tape and weights observed on its base run."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pytest

from woof.hex.torch_bridge.training.onset_manifest import bind_tape


def test_static_and_recorded_flux_tables_bind_to_same_onset_capture(tmp_path):
    table = np.arange(12,dtype=np.float32).reshape(3,4)
    static = tmp_path/"static.npy"
    np.save(static,table)
    tape=tmp_path/"tape"
    tape.mkdir()
    context = {"case":{"files":{"init":"base"}},"base_flux_sha256":hashlib.sha256(static.read_bytes()).hexdigest()}
    (tape/"training-context.json").write_text(json.dumps(context))
    (tape/"physics-decisions.json").write_text('{"hold_new_cloud_radius":true}')
    manifest=tmp_path/"op.json"
    manifest.write_text('{"tempo":{"mode":"all"}}')
    path = tmp_path/"recorded.npy"
    repeated=np.repeat(table[None],3,axis=0)
    np.save(path,repeated)
    result,pin=bind_tape(manifest,tape,{"init_sha256":"base"},path,2,tmp_path)
    assert json.loads(result.read_text())["training_cloud_onset"]["sha256"]==pin
    repeated[1,0,0]+=1
    np.save(path,repeated)
    with pytest.raises(ValueError,match="tables differ"):
        bind_tape(manifest,tape,{"init_sha256":"base"},path,2,tmp_path)
    with pytest.raises(ValueError,match="initial forecast"):
        bind_tape(manifest,tape,{"init_sha256":"other"},static,2,tmp_path)

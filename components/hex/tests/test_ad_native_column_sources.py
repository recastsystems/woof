import importlib.util
import json
from pathlib import Path

import pytest

def test_column_plan_identifies_source_and_independent_rate_destinations(tmp_path):
    from woof.hex.torch_bridge.training import native_column_gradient as mod
    steps,nz,n=3,2,3
    size=n*nz*4
    table={"theta":{"ptr":1000},"qv":{"ptr":2000}}
    diag={"t2m":3000,"q2":4000,"surface_pressure":5000}
    allocations=[dict(id=i+1,recorded_base=address,bytes=(steps*size if i<2 else n*4),
                      memory="device",boundary_live_steps=[steps+1]) for i,address in enumerate([1000,2000,*diag.values()])]
    (tmp_path/"catalog-a.json").write_text(json.dumps({"allocations":allocations}))
    blocks=[[dict(function="external_tendency_f32",arguments=[
        {"bytes_hex":(n*nz).to_bytes(4,"little").hex()},
        {"target":{"allocation":j+1,"offset":k*size}},
        {"target":{"allocation":10+j,"offset":7*k}}]) for j in range(2)] for k in range(steps)]
    (tmp_path/"plan.json").write_text(json.dumps(dict(blocks=blocks,cadence=[(k,) for k in range(steps)])))
    receipt=tmp_path/"addresses.jsonl"
    receipt.write_text(json.dumps(dict(fields=["theta","qv"],shape=[nz,n],nsteps=steps,tables=table,
                                      diagnostic_device_addresses=diag))+"\n")
    plain=mod.maps(tmp_path,receipt,steps,nz,n)
    physical,inputs,outputs=mod.maps(tmp_path,receipt,steps,nz,n,with_destinations=True)
    assert plain==(physical,inputs)
    assert inputs==[[(1,k*size),(2,k*size)] for k in range(steps)]
    assert outputs==[[(10,k*7),(11,k*7)] for k in range(steps)]


@pytest.mark.parametrize("given", (None, "absent.npz"))
def test_a_missing_station_seed_names_the_writer(tmp_path, monkeypatch, given):
    """THE BREAKAGE (0.7.8): the guide and the changelog said a fit runs, and no command of the package writes the seed
    file the fit reads. The command says so, before it touches a card or makes a folder."""
    from woof.hex.torch_bridge.training import native_column_gradient as mod
    argv = ["native_column_gradient"]
    for name in ("plan", "addresses", "lib", "kernels", "bundle", "manifest", "out", "work"):
        argv += ["--" + name, str(tmp_path / name)]
    if given:
        argv += ["--seed", str(tmp_path / given)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="training.station_seed --help"):
        mod.main()
    assert not (tmp_path / "out").exists() and not (tmp_path / "work").exists()


def test_the_guide_names_the_station_seed_writer():
    from woof.hex.torch_bridge.training import station_seed
    guide = (Path(__file__).resolve().parents[1] / "docs/differentiable/TRAINING.md").read_text(encoding="utf-8")
    assert station_seed.__name__ in guide and callable(station_seed.write_seed)


def test_station_seed_reverse_matches_an_independent_finite_difference():
    torch = pytest.importorskip("torch")
    import numpy as np
    from woof.hex.torch_bridge.training.station_seed import differentiate
    from woof.hex.torch_bridge.training.station_loss import station_loss

    state = {"t2m":np.array([280.,293.,284.]), "q2":np.array([.006,.01,.005]),
             "surface_pressure":np.array([100000.,97000.,95000.])}
    rows = np.array([[0,280.4,278.],[0,281.,np.nan],[1,292.,287.]])
    _, grad = differentiate(state, rows)
    for key, h in (("t2m",.0001),("q2",1.e-8),("surface_pressure",.1)):
        def score(delta):
            data = {k:torch.tensor(v+(delta if k == key else 0.)) for k,v in state.items()}
            return station_loss(data,rows).item()
        assert grad[key][2] == 0.
        assert grad[key].sum() == pytest.approx((score(h)-score(-h))/(2*h), rel=1.e-6, abs=1.e-9)

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from woof.hex.torch_bridge.column_tendency import ColumnPhysicsCorrector, INPUTS, LEVELS, THETA_CAP, QV_CAP, encode, save_weights, load_weights


def test_compact_and_recording_tables_have_identical_physical_forcing(tmp_path):
    x = np.random.default_rng(42).normal(size=(7,INPUTS)).astype(np.float32)
    model = ColumnPhysicsCorrector()
    target = tmp_path / "weights.npz"
    save_weights(target,model)
    copy = load_weights(target)
    compact = encode(copy,x,59)
    for n,array in encode(model,x,59,steps=3).items():
        assert np.allclose(array,compact[n][None],rtol=0,atol=0)
        assert np.count_nonzero(compact[n][LEVELS:])==0
        assert np.max(np.abs(compact[n])) <= (THETA_CAP if n=="theta" else QV_CAP)


def test_same_parameter_vjp_as_explicit_per_step_rates():
    torch.manual_seed(37)
    x = torch.randn(6,INPUTS)
    a,b = ColumnPhysicsCorrector(),ColumnPhysicsCorrector()
    gradients = torch.randn(3,2,LEVELS,6)
    low1 = torch.stack(a(x))
    low2 = torch.stack(b(x))
    (low1[None].expand_as(gradients)*gradients).sum().backward()
    torch.autograd.backward(low2,gradients.double().sum(0).float())
    for p,q in zip(a.parameters(),b.parameters(),strict=True):
        torch.testing.assert_close(p.grad,q.grad,rtol=2e-5,atol=1e-7)


def test_native_daily_inputs_produce_pytorch_adamw_update():
    from woof.hex.torch_bridge.column_optimizer import accumulate_window_gradients,adam_update,trial
    rng=np.random.default_rng(17)
    days=[(rng.normal(size=(6,INPUTS)).astype("f4"),rng.normal(size=(LEVELS,6)),rng.normal(size=(LEVELS,6))) for _ in range(2)]
    model=ColumnPhysicsCorrector();control=ColumnPhysicsCorrector()
    accumulate_window_gradients(model,days)
    objective=0
    for x,a,b in days:
        f,g=control(torch.from_numpy(x))
        objective+=(f*torch.from_numpy(a*.5).float()).sum()+(g*torch.from_numpy(b*.5).float()).sum()
    objective.backward()
    adam=torch.optim.AdamW(control.parameters(), lr=.002, weight_decay=0, foreach=False)
    adam.step()
    center={k:v.detach().clone() for k,v in model.named_parameters()}
    displacement,moments=adam_update(model,step=1)
    assert len(moments)==2*len(center)
    trial(model,center,displacement,0)
    for k,v in model.named_parameters():
        torch.testing.assert_close(v,dict(control.named_parameters())[k],rtol=2e-5,atol=2e-7)
    trial(model,center,displacement,1)
    for k,v in model.named_parameters():
        torch.testing.assert_close(v-center[k],displacement[k]*.5,rtol=2e-5,atol=1e-7)

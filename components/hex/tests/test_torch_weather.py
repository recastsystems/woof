# SPDX-License-Identifier: Apache-2.0
"""Small algebra checks for the optional physical tensor interface."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from woof.hex.torch_bridge.weather import WeatherGrid, Channels, T, T2, decode_prediction
from woof.hex.torch_bridge.remap import Mesh, Stencil, vertical, pressure


def grid():
    return WeatherGrid(torch.tensor([-90., 0., 90.]), torch.arange(0., 360., 90.), (500, 850))


@pytest.mark.parametrize("layout,names", [("anemoi", ["t_850","2t","t_500"]),
                                          ("earth2studio", ["t850","t2m","t500"])])
def test_channel_order_and_backward(layout, names):
    channels = Channels(grid(), layout, names, north_first=True)
    t = torch.arange(48.).view(2,2,3,4).requires_grad_()
    f = {T:t, T2:t[:,0] * 2}
    packed = channels.pack(f)
    assert packed.flatten()[0] == t[0,1,-1,0]
    out = channels.unpack(packed)
    for key in f:
        assert torch.equal(f[key], out[key])
    (out[T].sum() + out[T2].sum()).backward()
    assert torch.equal(t.grad[:,0], torch.full_like(t[:,0],3))
    with pytest.raises(ValueError, match="incomplete"):
        Channels(grid(), layout, names[:1])


def test_periodic_and_point_grid():
    x = torch.arange(12.).view(3,4).requires_grad_()
    op = Stencil.latlon(grid(), torch.tensor([0., 0.]), torch.tensor([-45.,315.]))
    y = op(x.flatten())
    assert y.tolist() == [5.5,5.5]
    y.sum().backward()
    assert x.grad[1].tolist() == [1,0,0,1]
    p = WeatherGrid(torch.tensor([-10.,45.]), torch.tensor([359.,1.]), (500,850), paired=True)
    channels = Channels(p, "anemoi", ["t_500", "t_850"])
    f = {T:torch.rand(1,2,2)}
    assert torch.equal(channels.unpack(channels.pack(f))[T], f[T])
    with pytest.raises(ValueError, match="seam"):
        WeatherGrid(torch.arange(2.), torch.tensor([0.,360.]))


def test_log_pressure_and_moving_levels():
    p = torch.tensor([[100.,150.],[200.,300.],[400.,600.]],dtype=torch.float64,requires_grad=True)
    y = torch.tensor([[170.,190.],[230.,405.]],dtype=torch.float64,requires_grad=True)
    x = p.detach().log().requires_grad_()
    torch.testing.assert_close(vertical(x,p,y),y.log())
    assert torch.autograd.gradcheck(vertical, (x,p,y))


def test_decoder_preserves_residual_derivative():
    e = SimpleNamespace(target_channel_layout=[(T,6,2),(T2,6,1)], input_variables=[T,T2], static_variables=[],
                        diffs_stddev_by_level={T:[3.,4.],T2:5.}, nan_fill_values={})
    raw = torch.ones(1,3,2,4,requires_grad=True)
    history = {T:torch.zeros(1,2,2,2,4), T2:torch.ones(1,2,2,4,requires_grad=True)}
    y = decode_prediction(e,raw,history)
    assert (y[T2] == 6).all()
    sum(x.sum() for x in y.values()).backward()
    assert raw.grad[0,:,0,0].tolist() == [3,4,5]
    assert history[T2].grad[0,:,0,0].tolist() == [0,1]


def test_balance_against_engine_stencil():
    from woof.hex.zoom_roster import hydrostatic_residual
    from woof.hex.torch_bridge.weather import PS
    n,k = 3,4
    a = torch.ones(k,n,dtype=torch.float64)
    mesh = Mesh(None,None,a[0],torch.arange(k+1)[:,None]*100.*a[0],a,a,300*a,
                a[:,0]*.5,a[:,0]*.5,a[:,0]*.01,a[:,0]*.01,None,None,None,None,None)
    t, q = (a*285).requires_grad_(), (a*.008).requires_grad_()
    ps = (a[0]*98000).requires_grad_()
    bg = mesh.balance(t,q,ps)
    def fn(t,q,ps):
        r = mesh.balance(t,q,ps,dry_mass=mesh.dry_mass(bg["rho"]).detach())
        return r["rho"],r["theta"],r[PS]
    assert torch.autograd.gradcheck(fn,(t,q,ps),atol=1e-5)
    fields = {k:x.detach().numpy().T for k,x in bg.items() if k != PS}
    residual = hydrostatic_residual(**fields,condensate=np.zeros((n,k)),zz=a.T.numpy(),
                                    rho_base=a.T.numpy(),theta_base=300*a.T.numpy(),
                                    fzm=mesh.fzm.numpy(),fzp=mesh.fzp.numpy(),rdzu=mesh.rdzu.numpy())
    assert np.max(residual) < 1.e-9
    assert (pressure(bg).diff(dim=0)<0).all()


def test_gfs_shared_and_per_step_cotangents(monkeypatch):
    import sys
    from woof.hex.torch_bridge.global_window import _Corrected
    monkeypatch.setitem(sys.modules, "cupy", np)
    data = np.arange(12.).reshape(3,4)
    base = {"dtheta":data, "dqv":data}
    op = SimpleNamespace(forward_step=lambda *a: base, ad_step=lambda *a: a[1])
    view = _Corrected(op, {"theta":data, "qv":np.stack((data,2*data))})
    for k in (1,0):
        t = view.forward_step(k,None,None,1.)
        np.testing.assert_array_equal(t["dtheta"], 2*data)
        np.testing.assert_array_equal(t["dqv"], (2+k)*data)
        assert view.ad_step(k,t,None,1.) is t
    np.testing.assert_array_equal(view.grad["theta"], 4*data)
    np.testing.assert_array_equal(view.grad["qv"], np.stack((2*data,3*data)))
    assert base["dtheta"] is data
    with pytest.raises(RuntimeError, match="duplicate"):
        view.ad_step(1,base,None,1.)


def test_regional_boundary_context_restores_native_series():
    from woof.hex.torch_bridge.regional import _driving
    native = SimpleNamespace(boundary_times=[0.], _boundary=["base"])
    with pytest.raises(ValueError, match="interrupted"):
        with _driving(native, (0.,60.), ["one","two"]):
            assert native._boundary == ["one","two"]
            raise ValueError("interrupted")
    assert native.boundary_times == [0.] and native._boundary == ["base"]


@pytest.mark.parametrize("padding", [0, 2])
def test_coupling_round_trip_and_gradients_with_terrain(padding):
    from woof.hex.torch_bridge.regional import RegionalLayer
    k, n = 3, 3
    nz = torch.ones(k,n)
    mesh = Mesh(None,None,None,None,nz*1.02,None,None,nz[:,0]*.5,nz[:,0]*.5,None,nz[:,0]*.1,
                torch.tensor([[0,1],[1,2],[2,-1],[0,-1]]),torch.tensor([[0,3],[0,1],[1,2]]),None,None,None)
    model = SimpleNamespace(nz=k,n_cells=n,n_edges=4,n_cells_pad=n+1,n_edges_pad=5,n_scalars=1,pinned_snapshots=False,
                            bdy_cell_idx_d=np.array([2,3]),bdy_edge_idx_d=np.array([2,3,4]),
                            scalar_names=("qv",),terrain=SimpleNamespace(zb_cell=np.ones((4,n,2))*.1,
                                                                        zb3_cell=np.ones((4,n,2))*.02))
    mesh.lat = torch.zeros(n)
    if padding:
        # A global cold start can retain more edge slots than the solver.
        mesh.edges = torch.nn.functional.pad(mesh.edges, (0, padding), value=-1)
    layer = RegionalLayer(model,mesh)
    u = torch.randn(k,4,requires_grad=True)
    w = torch.randn(k+1,n,requires_grad=True)
    state = dict(rho=nz*1.2,theta=nz*300,qv=nz*.01,u=u,w=w)
    base = {"scalars":torch.zeros(1,k,n+1)}
    new = layer.physical(layer.couple(state,base=base))
    for name in ("rho","theta","qv","u"):
        torch.testing.assert_close(new[name],state[name])
    torch.testing.assert_close(new["w"][1:-1],w[1:-1])
    new["w"].sum().backward()
    torch.testing.assert_close(w.grad[1:-1],torch.ones_like(w[1:-1]))
    torch.testing.assert_close(u.grad,torch.zeros_like(u))

    mesh.ring = torch.tensor([0,0,1])
    current = layer.couple({**state, "u":u.detach(), "w":w.detach()},base=base)
    bias = torch.tensor(2.,requires_grad=True)
    target = layer.couple({**state, "theta":state["theta"]+bias},base=base)
    passthrough = SimpleNamespace(mesh=mesh,timescale_s=20.,lowpass=lambda v:v)
    update = layer.relax(current,target,passthrough,20.,fields=("theta",))
    assert torch.equal(update["rho_theta"][:,2:],current["rho_theta"][:,2:])
    assert torch.equal(update["rho"],current["rho"])
    theta = layer.physical(update)["theta"]
    theta[0,0].backward()
    assert bias.grad.item() == pytest.approx(1-np.exp(-1),rel=1.e-6)

    if padding:
        mesh.edges[0, 2] = 1
        with pytest.raises(ValueError, match="active edge"):
            RegionalLayer(model,mesh)


def test_portable_recipe(tmp_path):
    from woof.hex.torch_bridge.pretrained import HexConfig, HexForWeatherForecasting
    import json
    m = HexForWeatherForecasting().edit({"mult.qv":.98})
    d = m.save_pretrained(tmp_path/"local")
    loaded = HexForWeatherForecasting.from_pretrained(d)
    assert loaded.recipe.recipe_id == m.recipe.recipe_id
    assert loaded.recipe.env()["WOOF_HEX_TENDENCY_MULTIPLIERS"] == "qv=0.98"
    assert HexConfig.from_pretrained(d) == loaded.config
    with pytest.raises(FileExistsError):
        loaded.save_pretrained(d)
    doc = json.loads((d/"recipe.json").read_text())
    doc["options"]["mult.qv"] = 1.03
    (d/"recipe.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="digest"):
        HexForWeatherForecasting.from_pretrained(d)


def test_library_registration(tmp_path):
    pytest.importorskip("transformers",minversion="5.26.0")
    from transformers import AutoModel
    from woof.hex.torch_bridge.huggingface import register_transformers
    from woof.hex.torch_bridge.pretrained import HexForWeatherForecasting
    m = HexForWeatherForecasting().edit({"mult.qv":1.04})
    d = m.save_pretrained(tmp_path/"model")
    register_transformers()
    loaded = AutoModel.from_pretrained(d,local_files_only=True)
    assert loaded.hex.recipe.sha256 == m.recipe.sha256
    loaded.save_pretrained(tmp_path/"again")
    assert HexForWeatherForecasting.from_pretrained(tmp_path/"again").config == m.config


def test_loss_skips_missing_reports_and_keeps_gradient():
    from woof.hex.torch_bridge.metrics import HillclimbLoss
    from woof.hex.hillclimb.bench_common import load_cases
    loss = HillclimbLoss(["surface_rmse"])
    with pytest.raises(ValueError,match="threshold"):
        HillclimbLoss(["rain_ets"])
    p = torch.tensor([2.,3.,4.],requires_grad=True)
    h = load_cases()["leads_h"][0]
    eq,obs = f"eq_{h}_surface_",f"obs_{h}_surface_"
    truth = {obs+k:torch.zeros(3) for k in ("t","u","v","lat")}
    truth[obs+"qct"] = torch.tensor([True,False,True])
    pred = {eq+"t":p,eq+"u":torch.tensor([float("nan"),1.,2.]),eq+"v":torch.ones(3)}
    loss(pred,truth).backward()
    assert p.grad[1] == 0 and p.grad[2] > 0 and torch.isfinite(p.grad).all()
    truth[obs+"qct"][:] = False
    with pytest.raises(ValueError, match="undefined hillclimb terms .*surface_rmse"):
        loss(pred, truth)


def test_spectral_amplitude_and_adjoint():
    from woof.hex.torch_bridge.nudging import SpectralNudging
    # On a two-cell unit mesh the contrast has eigenvalue 2.
    mesh = SimpleNamespace(area=torch.ones(2,dtype=torch.double),cells=torch.tensor([[0,1],[1,-1]]),
                           conductance=torch.ones(2,dtype=torch.double))
    nudge = SpectralNudging(mesh,wavelength_m=2*np.pi/np.sqrt(2),timescale_s=30.)
    v = torch.tensor([3.,1.],dtype=torch.double,requires_grad=True)
    torch.testing.assert_close(nudge.lowpass(v),torch.tensor([2.5,1.5],dtype=v.dtype))
    mesh.area[1] = 2.
    nudge = SpectralNudging(mesh,wavelength_m=3.,timescale_s=30.)
    torch.testing.assert_close((nudge.lowpass(v)*mesh.area).sum(),(v*mesh.area).sum())
    assert torch.autograd.gradcheck(nudge.lowpass,(v,))


def test_global_tensor_multipliers_tangent_reverse_and_tape(monkeypatch):
    """Isolate the autograd boundary without a real CUDA recording."""
    import sys
    from woof.hex.torch_bridge.global_window import _Call, _Global, FIELDS

    fake = SimpleNamespace(asarray=np.asarray, asnumpy=np.copy, from_dlpack=np.from_dlpack,
                           zeros=np.zeros, float32=np.float32, float64=np.float64)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    a = np.arange(6, dtype=np.float32).reshape(2,3)

    class Window:
        start_saved = None
        x0 = {k:a for k in FIELDS}
        physics_op = SimpleNamespace(forward_step=lambda *args: {"dtheta":a},
                                     ad_step=lambda *args: None,
                                     tl_step=lambda *args: ({"dtheta":a*0}, None))

        def record_forward(self, steps):
            self.state_snaps = [0] * steps
            return {"rho_theta":sum(self.physics_op.forward_step(j,None,None,1.)["dtheta"]
                                    for j in range(steps))}

        def run_tl(self, dx):
            return {"rho_theta":sum(self.physics_op.tl_step(j,None,None,None,1.)[0]["dtheta"]
                                    for j in (0,1))}

        def run_ad(self, bars):
            for j in (1,0):
                self.physics_op.ad_step(j,{"dtheta":bars["rho_theta"]},None,1.)
            return {}

    w = Window()

    def record(rate, mult):
        call = _Call(w,2,(),("theta",),("rho_theta",),{"theta":mult.item()}, originals={"theta":{}})
        return _Global.apply(call,rate,mult)[0]

    rate = torch.ones(2,3,requires_grad=True)
    factor = torch.tensor(1.,requires_grad=True)
    ad = torch.autograd.forward_ad
    with ad.dual_level():
        y = record(ad.make_dual(rate,rate.detach()*3), ad.make_dual(factor,factor.detach()*2))
        primal, tangent = ad.unpack_dual(y)
        assert torch.equal(primal, 2*(torch.from_numpy(a)+1))
        assert torch.equal(tangent, 2*(2*torch.from_numpy(a)+3))
        primal.sum().backward()
    assert torch.equal(rate.grad,2*torch.ones_like(rate)) and factor.grad.item() == 2*a.sum()
    w.unruled_kernels = {"unknown_kernel"}
    with pytest.raises(RuntimeError, match="unknown_kernel"):
        record(rate, factor).sum().backward()
    w.unruled_kernels = {"validate_prep_v841_f32"}
    w.unfollowed_tables = {("unknown_table", 2)}
    with ad.dual_level(), pytest.raises(RuntimeError, match="unknown_table"):
        record(ad.make_dual(rate, rate.detach()), factor)
    w.unfollowed_tables = set()
    record(rate, factor).sum().backward()
    stale = record(rate,factor)
    w.record_forward(2)
    with pytest.raises(RuntimeError,match="replaced"):
        stale.sum().backward()


def test_doppler_height_projection_and_folded_velocity():
    from woof.hex.torch_bridge.radial import DopplerGates
    v = torch.tensor
    mesh = SimpleNamespace(lat=v([35.,36.,37.,38.]), lon=v([-97.]*4), ring=torch.zeros(4),
                           area=v([1.e7]*4), z=v([0.,200.,400.])[:,None].expand(3,4), zz=torch.ones(2,4),
                           reconstruct=lambda x: (x,2*x))
    r = DopplerGates(mesh, [35.,36.,37.,38.], [-97.]*4, [100.,200.,300.,-5.], [90.,0.,0.,0.], [0.,0.,90.,0.])
    x = v([[2.]*4,[4.]*4],requires_grad=True)
    pred = r({"u":x,"w":torch.full((3,4),5.)},fall_speed=1.)
    assert torch.allclose(pred[:3],v([2.,6.,4.])) and pred[3].isnan()
    obs = v([0.,0.,0.,0.])
    raw = r.loss(pred, obs)
    assert torch.allclose(raw,v(56./3))
    wrapped = r.loss(pred, obs+40, nyquist=20.)
    assert torch.allclose(wrapped,r.loss(pred,obs,nyquist=20.))
    wrapped.backward()
    assert torch.isfinite(x.grad).all() and x.grad[:,1].min() > 0
    with pytest.raises(ValueError, match="no usable"):
        r.loss(pred,obs,valid=[False]*4)


def test_physical_precision_and_member_are_checked_before_mapping():
    from woof.hex.torch_bridge.remap import ColumnMap
    mesh = SimpleNamespace(lat=torch.tensor([0.]), lon=torch.tensor([20.]))
    op = ColumnMap(grid(),mesh)
    f = {T:torch.ones(1,2,3,4)}
    with pytest.raises(ValueError, match="member"):
        op.sample(f, -1)
    with pytest.raises(ValueError, match="physical float32"):
        op.sample({T:f[T].half()})


@pytest.mark.parametrize("name,names,axis", [("anemoi",["t_850","tp","t_500"],4),
                                              ("earth2studio",["t850","tp","t500"],2)])
def test_preserve_explicit_parent_channels_and_gradients(name,names,axis):
    layout = Channels(grid(),name,names,north_first=True,carry=["tp"])
    x = torch.arange(48.).reshape(2,2,3,4).requires_grad_()
    parent = torch.randn((2,1,1,12,3) if axis==4 else (2,1,3,3,4),requires_grad=True)
    with pytest.raises(ValueError, match="matching parent"):
        layout.pack({T:x})
    packed = layout.pack({T:x},parent=parent)
    torch.testing.assert_close(packed.select(axis,1),parent.select(axis,1))
    torch.testing.assert_close(layout.unpack(packed)[T], x)
    packed.sum().backward()
    torch.testing.assert_close(x.grad,torch.ones_like(x))
    assert parent.grad.select(axis,1).min()==1 and parent.grad.select(axis,0).max()==0
    with pytest.raises(ValueError, match="unknown physical"):
        Channels(grid(),name,names)


def test_global_case_admission_and_monitor(monkeypatch, tmp_path):
    from woof.hex.torch_bridge import global_case
    from woof.hex.torch_bridge.global_window import _check_steps
    from woof.hex.ad import gfs_v17_door as door
    monkeypatch.delenv("GPUWM_NUMERICS",raising=False)
    kwargs = dict(mesh="x1.163842",grid="grid.nc",init="case",work_dir=tmp_path,steps=2)
    with pytest.raises(ValueError,match="start Python"):
        with global_case(**kwargs):
            pytest.fail()
    for key in ("GPUWM_NUMERICS","WOOF_HEX_NUMERICS"):
        monkeypatch.setenv(key,"strict")
    checks = []
    for key in ("refuse_missing_samf_nvcc","refuse_fast_reverse","refuse_uncovered"):
        monkeypatch.setattr(door,key,lambda mode:checks.append(mode))
    run = SimpleNamespace(window=SimpleNamespace(), _watching=True, build=lambda:checks.append("built"))
    monkeypatch.setattr(door,"Run",lambda args,mode:run)
    with global_case(**kwargs) as case:
        assert case is run and checks == ["param-grad"]*3+["built"]
        _check_steps(case.window,2)
        with pytest.raises(ValueError,match="at most 2"):
            _check_steps(case.window,3)
    assert not run._watching
    with pytest.raises(RuntimeError,match="closed"):
        _check_steps(run.window,1)


@pytest.mark.parametrize("chunk", [None, 1, 2, 5])
def test_cached_columns_match_serial_values_and_both_gradients(chunk):
    from woof.hex.torch_bridge.column_tendency import ColumnPhysicsCorrector, THETA_CAP, QV_CAP
    from woof.hex.torch_bridge.fast_columns import batched_rates
    model = ColumnPhysicsCorrector()
    x = torch.randn(3,17,31,generator=torch.Generator().manual_seed(37),requires_grad=True)
    inputs = (x,*model.parameters())

    def check(pair):
        theta,qv = pair
        assert theta.shape == qv.shape == (3,10,17)
        assert theta.is_contiguous() and qv.is_contiguous()
        loss = (theta/THETA_CAP).square().mean() + (qv/QV_CAP).mean()
        return (*pair,*torch.autograd.grad(loss,inputs))

    serial = tuple(torch.stack(a) for a in zip(*(model(v) for v in x)))
    expected = check(serial)
    actual = check(batched_rates(model,x,chunk_cases=chunk))
    for left,right in zip(actual,expected):
        torch.testing.assert_close(left,right,rtol=2.e-5,atol=2.e-7)
    with pytest.raises(ValueError,match="chunk_cases"):
        batched_rates(model,x,chunk_cases=0)
    with pytest.raises(ValueError,match="float32"):
        batched_rates(model,x.half())


def test_shared_rates_expire_without_a_dense_window(monkeypatch):
    import sys
    from woof.hex.torch_bridge.global_window import _Corrected
    monkeypatch.setitem(sys.modules,"cupy",np)
    rate = np.ones((2,3),np.float32)
    base = {"dtheta":rate*2}
    op = SimpleNamespace(forward_step=lambda *a:base,tl_step=lambda *a:(base,None),ad_step=lambda *a:a[1])
    view = _Corrected(op,{"theta":rate},rate_steps=2)
    view.rate_dot = {"theta":rate}
    for k in (0,1,2,3):
        val = 3 if k<2 else 2
        assert (view.forward_step(k,None,None,1)["dtheta"]==val).all()
        assert (view.tl_step(k,None,None,None,1)[0]["dtheta"]==val).all()
    for k in (3,2,1,0):
        assert view.ad_step(k,base,None,1) is base
    np.testing.assert_array_equal(view.grad["theta"],rate*4)


def test_recomputed_map_retains_pressure_and_ai_gradients():
    from woof.hex.torch_bridge.weather import Q, U, V, PS
    from woof.hex.torch_bridge.remap import StateMap
    k, n = 4, 4
    a = torch.ones(k,n,dtype=torch.float64)
    z = 100*torch.arange(k+1,dtype=a.dtype)[:,None].expand(k+1,n)
    mesh = Mesh(a[0]*0.,torch.arange(n,dtype=a.dtype)*90,a[0]*1.e6,z,a,a,300*a,
                a[:,0]*.5,a[:,0]*.5,a[:,0]*.01,a[:,0]*.01,
                torch.tensor([[0,1],[1,2],[2,3],[3,0]]),None,torch.ones(4,3),None,torch.zeros(n))
    op = StateMap(grid(),mesh)
    bg = mesh.balance(285*a,.008*a,98000*a[0])
    bg["u"] = a
    d = torch.ones((1,2,3,4),dtype=a.dtype)
    frame = {T:285*d,Q:.006*d,U:d*2,V:d*3,PS:torch.full((1,3,4),99000.,dtype=a.dtype)}
    for v in frame.values():
        v.requires_grad_()

    def result(mode):
        x = op.to_hex(frame,bg,fraction=.4,recompute=mode)
        loss = x["theta"].square().sum() + x["u"].sum() + x["rho"][:,0].sum()
        return (loss,*torch.autograd.grad(loss,tuple(frame.values())))

    for left,right in zip(result(True),result(False)):
        torch.testing.assert_close(left,right)


@pytest.mark.parametrize("arch", ["ColumnNet", "PhysConvNetV2"])
def test_stepwise_load_uses_checkpoint_level_count(tmp_path, arch):
    from woof.hex.ad.learned_correction import load_network, _models
    network = _models()[arch](n_lev=4)
    path = tmp_path / "weights.pt"
    torch.save({"model": network.state_dict()}, path)
    restored = load_network(path, arch)
    assert not restored.training
    for key, weight in restored.state_dict().items():
        assert torch.equal(weight, network.state_dict()[key])
    with pytest.raises(ValueError, match="has 4 levels"):
        load_network(path, arch, n_lev=5)
    other = "ColumnNet" if arch == "PhysConvNetV2" else "PhysConvNetV2"
    with pytest.raises(ValueError, match=f"{other} requested but checkpoint contains {arch}"):
        load_network(path, other)


def test_stepwise_column_slabs_replay_their_own_geometry(monkeypatch):
    from woof.hex.torch_bridge.feedback import RegionalCorrection, ColumnInputs
    from datetime import datetime
    k, n = 3, 4099
    sample = torch.ones(k, n)
    mesh = SimpleNamespace(lat=sample[0], lon=sample[0], zz=sample, ring=torch.zeros(n), reconstruct=lambda x: (x, x))
    mesh.ring[0] = 1
    layer = SimpleNamespace(mesh=mesh, n_cells=n, nz=k, native=SimpleNamespace(dt=20.),
                            _validate=lambda *args: None, _edge_mass=lambda r: r)
    def prepare(self, *args):
        self.zz = sample
        self.lat = self.lon = sample[0].deg2rad()
        self.dt = 20.
        self.start = datetime(2025, 2, 8)
    def features(self, t, q, r, u, v, utc, cols):
        assert utc.second == 20
        return (t*(1 + cols.start / 4096)).T[:, None, :], {"trop_mask": torch.ones_like(t)}
    monkeypatch.setattr(ColumnInputs, "prepare", prepare)
    monkeypatch.setattr(ColumnInputs, "_features", features)
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.coeff = torch.nn.Parameter(torch.tensor(1.e-8))
        def forward(self, x, aux):
            return (x*self.coeff).expand(-1, 4, -1)
    net = Head()
    state = dict(rho=torch.ones(k, n+1), rho_u=torch.ones(k, n+1), scalars=torch.zeros(1, k, n+1),
                 rho_theta=torch.ones(k, n+1, requires_grad=True))
    scale = torch.tensor(1., requires_grad=True)
    update = RegionalCorrection(layer, "unused", net, scale=scale, duration_steps=1)
    rates = update.rates(1, state)
    assert update(2, state) is state
    assert rates["theta"][0, 0] == 0
    rates["theta"].sum().backward()
    g = state["rho_theta"].grad
    assert (g[:, 0] == 0).all() and (g[:, -1] == 0).all()
    assert (g[:, 1:4096] == 1.e-8).all() and (g[:, 4096:-1] == 2.e-8).all()
    assert net.coeff.grad == k*(4095+6)
    torch.testing.assert_close(scale.grad, rates["theta"].detach().sum())


def test_earth2studio_preserves_graph_and_advances_the_parent_lead():
    pytest.importorskip("earth2studio", minversion="1.0.0")
    from datetime import datetime
    from earth2studio.utils import coord_array_like, from_torch
    from woof.hex.torch_bridge.earth2studio import HexForecast

    mesh = SimpleNamespace(lat=torch.tensor([30.]))
    grid = WeatherGrid(torch.tensor([-45., 45.]), torch.tensor([0., 180.]))
    native = SimpleNamespace(physics_op=SimpleNamespace(start_time=datetime(2025, 2, 8, 12)), dt=20.)
    model = SimpleNamespace(geometry=SimpleNamespace(mesh=mesh), config=SimpleNamespace(steps=2),
                            layer=None, window=native)
    model.weather_step = lambda mapping, state, **kw: state*2 + kw["parent"]
    layer = HexForecast(model, SimpleNamespace(grid=grid, mesh=mesh), ["t2m"])
    coords = coord_array_like(layer.input_coords(), {
        "time": np.array(["2025-02-08T06"], dtype="datetime64[ns]"),
        "lead_time": np.array([6], dtype="timedelta64[h]"),
    })
    x = torch.ones(coords.shape, requires_grad=True)
    field = from_torch(3*x, coords, backend="torch")
    parent = from_torch(5*x, layer.output_coords(coords), backend="torch")
    with pytest.raises(ValueError, match="UTC valid time"):
        layer(field, parent=field)
    with pytest.raises(ValueError, match="lat differs"):
        layer.output_coords(coord_array_like(coords, {"lat": np.asarray([45.1, -45.])}))
    y = layer(field, parent=parent)
    assert y.lead_time.values[0] == np.timedelta64(21640, "s")
    result, _ = y.e2s.to_torch()
    result.sum().backward()
    assert (x.grad == 11).all()

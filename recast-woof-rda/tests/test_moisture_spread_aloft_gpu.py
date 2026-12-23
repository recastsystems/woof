"""The 4D-Var engine's moisture control follows what the air can hold.

The recipe's spread (1.3 to 1.6 g/kg) reached the stratosphere unchanged, and the analysis of 21 Dec 2026, 08Z held
0.1 g/kg of ice at 15 km over half the domain where the background had none.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device", allow_module_level=True)
except Exception as exc:
    pytest.skip(f"no CUDA device ({exc})", allow_module_level=True)

from woof_rda.engines.fourdvar.compiled_hrrrv5_model import RD, RVORD  # noqa: E402
from woof_rda.engines.fourdvar.distributed_4dvar import DistributedInnerPhysicsControlTransform  # noqa: E402
from woof_rda.engines.fourdvar.obs_and_b_gpu import ControlConfig, ControlToMpasTransform, moisture_spread_shape, rain_spread_shape  # noqa: E402
from woof_rda.engines.fourdvar.synoptic_control import SynopticPlusConvControlTransform  # noqa: E402

NZ, NC = 24, 40


def column(t_sfc=296.0):
    """(rho_dry, theta, qv, z) of an 11 km troposphere under a 215 K stratosphere, (nz, nCells) float32."""
    z = np.linspace(100.0, 23000.0, NZ)
    t = np.maximum(215.0, t_sfc - 6.5e-3 * z)
    p = 1.0e5 * np.exp(-np.concatenate([[z[0] / 8000.0], np.cumsum(np.diff(z) * 9.81 / (287.0 * 0.5 * (t[1:] + t[:-1]))) + z[0] / 8000.0]))
    qv = np.maximum(2.0e-6, 0.010 * np.exp(-z / 2500.0))
    f = lambda x: cp.asarray(np.repeat(x[:, None], NC, 1), dtype=cp.float32)
    return f(p / (RD * t * (1 + RVORD * qv))), f(t * (1.0e5 / p) ** (287.0 / 1004.5)), f(qv), f(z)


def test_the_spread_ends_where_the_air_holds_nothing():
    rho, th, qv, z = column()
    s, h = cp.asnumpy(moisture_spread_shape(rho, th, qv, z))[:, 0], cp.asnumpy(z)[:, 0]
    assert s[h < 1000.0].min() > 0.99          # the warm, moist levels keep the recipe's number
    assert np.all(np.diff(s[h < 11000.0]) <= 1e-6)
    assert 0.0016 * s[(h > 14000.0) & (h < 17000.0)].max() < 2.0e-5   # was 1.6e-3
    assert 0.0016 * s[h > 19000.0].max() < 2.0e-5
    winter = cp.asnumpy(moisture_spread_shape(*column(268.0)))[0, 0]
    assert 0.2 < winter < 0.6                  # cold air at the ground: a fifth of what it can hold


class Same:
    """A correlation that leaves the field as it is; its own transpose."""

    def apply_sqrt(self, x):
        return cp.ascontiguousarray(x).astype(cp.float32)

    apply_sqrt_t = apply_sqrt

    def fwd(self, x):
        return x.reshape(NC, NZ)

    def adj(self, x):
        return x.ravel()


def transforms():
    rho, th, qv, z = column()
    wide, nE = NC + 1, 6
    zero = cp.zeros((NZ, NC), cp.float32)
    sc = cp.zeros((8, NZ, wide), cp.float32); sc[0, :, :NC] = qv
    rt = cp.zeros((NZ, wide), cp.float32); rt[:, :NC] = rho * th * (1 + np.float32(RVORD) * qv)
    model = NS(n_edges=nE, n_edges_pad=nE + 1, n_cells_pad=wide, rho_edge0_d=cp.ones((NZ, nE), cp.float32), edge_keep_d=cp.ones(nE + 1, cp.float32),
               rho_if0_d=cp.ones((NZ + 1, NC), cp.float32), cell_uv_to_edge=lambda u, v: cp.zeros((NZ, nE + 1), cp.float32),
               cell_uv_to_edge_adj=lambda a: (cp.zeros((NZ, NC), cp.float32), cp.zeros((NZ, NC), cp.float32)),
               tskin0_d=cp.zeros(wide, cp.float32), tsoil0_d=cp.zeros(wide, cp.float32))
    # every field but the moisture and temperature ones is held, so the check below is of those alone
    cfg = ControlConfig(sigma_u=0.0, sigma_v=0.0, sigma_w=0.0, sigma_sr=0.0, sigma_ss=0.0, sigma_sg=0.0, sigma_qv=0.0002, couple_nr_to_qr=False)
    pad = {"rho": cp.zeros((NZ, wide), cp.float32), "rho_theta": rt, "rho_u": cp.zeros((NZ, nE + 1), cp.float32),
           "rho_w": cp.zeros((NZ + 1, wide), cp.float32), "scalars": sc}
    pad["rho"][:, :NC] = rho
    size = NC * NZ
    common = dict(model=model, cfg=cfg, nC=NC, nz=NZ, n_fields=8, field_size=size, B_dyn=Same(), B_hyd=Same(), bg_pad=pad, rho_zz0=rho, qv0=qv, th0=th,
                  qr0=zero, qs0=zero, qg0=zero, sr0=zero, ss0=zero, sg0=zero, rho_dry0=rho, int_mask_nzc=cp.ones((1, NC), cp.float32),
                  qv_shape=moisture_spread_shape(rho, th, qv, z), qr_shape=rain_spread_shape(rho, th, qv, zero))
    syn = dict(syn_B=Same(), w_syn_uv=0.0, w_syn_tq=1.0, sigma_syn=(0.0, 0.0, 1.0, 0.0002), storm_taper_nzc=None, n_base=8 * size, syn_field_size=size,
               large=None)          # the recipe's large part, not the true spread's
    base = ControlToMpasTransform.__new__(ControlToMpasTransform); base.__dict__.update(common, total_size=8 * size)
    two = SynopticPlusConvControlTransform.__new__(SynopticPlusConvControlTransform)
    two.__dict__.update(syn, base=base, model=model, cfg=cfg, total_size=12 * size)
    none = lambda *a: None
    many = DistributedInnerPhysicsControlTransform.__new__(DistributedInnerPhysicsControlTransform)
    many.__dict__.update(common, **syn, nC_own=NC, nC_local=NC, nE_local=nE, rho_dry0_own=rho, edge_own_keep_d=cp.ones(nE, cp.float32),
                         halo_exch=NS(exchange_cell_1ring_nzc_fwd=none, exchange_cell_1ring_nzc_ad=none), n_atm=12 * size, total_size=12 * size + 4,
                         sfc_B=NS(fwd=lambda v: cp.zeros(NC, cp.float32), adj=lambda a: cp.zeros(4, cp.float32)), sigma_tskin=0.0, soil_couple=0.0,
                         land_keep_own=cp.ones(NC, cp.float32))
    return {"one card, storm scale": base, "one card": two, "several cards": many}


@pytest.mark.parametrize("name", ["one card, storm scale", "one card", "several cards"])
def test_every_transform_uses_it_and_its_adjoint_is_exact(name):
    x = transforms()[name]
    zero = x.forward(cp.zeros(x.total_size, cp.float32))[0]
    assert cp.array_equal(zero["scalars"][0, :, :NC], x.bg_pad["scalars"][0, :, :NC] if hasattr(x, "bg_pad") else x.base.bg_pad["scalars"][0, :, :NC])
    rng = np.random.default_rng(7)
    size = NC * NZ
    v = cp.zeros(x.total_size, cp.float32)
    blocks = [4] if x.total_size == 8 * size else [4, 11]
    for b in blocks:
        v[b * size:(b + 1) * size] = cp.asarray(rng.standard_normal(size) * 0.3, cp.float32)
    # one unit of control at every level: the vapour it adds
    one = cp.zeros(x.total_size, cp.float32); one[4 * size:5 * size] = 1.0
    dq = cp.asnumpy((x.forward(one)[0]["scalars"][0, :, :NC] - zero["scalars"][0, :, :NC]))[:, 0]
    assert dq[0] == pytest.approx(0.0002, rel=0.02) and 0.0 <= dq[-1] < 1.0e-7
    # <F(v) - F(-v), y> / 2 against <v, F'(0)^T y>, y on vapour alone, where F is linear between its bounds
    y = {k: cp.zeros_like(a) for k, a in zero.items()}
    inside = cp.asarray((np.arange(NZ) < 8)[:, None], cp.float32)
    y["scalars"][0, :, :NC] = cp.asarray(rng.standard_normal((NZ, NC)), cp.float32) * inside
    up, cache = x.forward(v); dn, _ = x.forward(-v)
    left = float(((up["scalars"][0].astype(cp.float64) - dn["scalars"][0]) * y["scalars"][0]).sum()) / 2
    right = float((x.adjoint(y, x.forward(cp.zeros_like(v))[1]).astype(cp.float64) * v).sum())
    assert left == pytest.approx(right, rel=2e-3)


@pytest.mark.parametrize("name", ["one card, storm scale", "one card", "several cards"])
def test_no_new_rain_in_air_far_below_freezing(name):
    """22 Dec 2026 04Z: 2.4 g/kg of new rain at -38 C froze and fell out as a round spot of graupel no radar saw."""
    from woof_rda.engines.fast.tempo_refl_gpu import Q_EPS_R

    x = transforms()[name]
    b, size = getattr(x, "base", x), NC * NZ
    rho, th, qv, z = column()
    t = np.maximum(215.0, 296.0 - 6.5e-3 * cp.asnumpy(z)[:, 0])
    x.cfg.sigma_sr = 0.024
    trace = np.float32(1.5e-6)                                     # rain too thin to count as the forecast's
    b.qr0 = cp.full((NZ, NC), trace, cp.float32); b.sr0 = cp.sqrt(b.qr0 + np.float32(Q_EPS_R)); b.bg_pad["scalars"][2, :, :NC] = trace
    one = cp.zeros(x.total_size, cp.float32); one[5 * size:6 * size] = 1.0
    qr = cp.asnumpy(x.forward(one)[0]["scalars"][2, :, :NC])[:, 0]
    assert qr[t > 280.0].min() > 1.0e-4                            # warm air: the recipe's spread
    assert qr[t < 258.0].max() < 3.0e-6                            # -15 C and colder: none
    b.qr_shape = rain_spread_shape(rho, th, qv, cp.full((NZ, NC), 1.0e-4, cp.float32))
    assert float(b.qr_shape.min()) == 1.0                          # rain the forecast has may be changed anywhere
    b.qr_shape = rain_spread_shape(rho, th, qv, b.qr0)
    # the rain is a square of the control: (F(v) - F(-v)) / 2 is exactly linear while no point reaches zero
    rng = np.random.default_rng(3)
    v = cp.zeros(x.total_size, cp.float32); v[5 * size:6 * size] = cp.asarray(rng.uniform(-0.01, 0.01, size), cp.float32)
    zero = x.forward(cp.zeros_like(v))
    y = {k: cp.zeros_like(a) for k, a in zero[0].items()}
    y["scalars"][2, :, :NC] = cp.asarray(rng.standard_normal((NZ, NC)), cp.float32)
    up, dn = x.forward(v)[0]["scalars"][2].astype(cp.float64), x.forward(-v)[0]["scalars"][2]
    left = float(((up - dn) * y["scalars"][2]).sum()) / 2
    right = float((x.adjoint(y, zero[1]).astype(cp.float64) * v).sum())
    assert left == pytest.approx(right, rel=2e-3)


def test_rain_just_below_freezing_stays_allowed():
    """The split the fast engine uses for its echo increment (nl4dvar_solver_gpu.py): half at 271.5 K, width 1.8 K."""
    t = np.array([[274.0, 273.15, 271.5, 268.15, 263.15, 258.15]], np.float32)
    p = np.float32(7.0e4)
    f = cp.asnumpy(rain_spread_shape(cp.asarray(p / (RD * t), cp.float32), cp.asarray(t * (1.0e5 / p) ** (2.0 / 7.0), cp.float32),
                                     cp.zeros((1, 6), cp.float32), cp.zeros((1, 6), cp.float32)))[0]
    assert f == pytest.approx([0.80, 0.71, 0.50, 0.135, 0.0096, 0.0006], abs=0.02)

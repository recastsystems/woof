"""The fast forms no whole scheme's test reaches: each against the form it replaces, with one judge for size and shift."""
import numpy as np
import pytest
from conftest import requires_gpu
from fast_form_columns import columns, faults, forget_compiled, nudge

pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.fixture(autouse=True)
def _fast_numerics(monkeypatch):
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    monkeypatch.setattr(numerics, "_mode", "fast")


def _host(fields):
    import cupy as cp
    return {name: cp.asnumpy(array).astype(np.float64) for name, array in fields.items()}


def _judge(monkeypatch, made, switch):
    """``made(seed)`` under the ordinary form, a nudged input, and the fast form."""
    monkeypatch.setenv(switch, "0")
    ordinary, nudged = _host(made(None)), _host(made(7))
    monkeypatch.setenv(switch, "1")
    fast = _host(made(None))
    assert any((fast[name] != ordinary[name]).any() for name in fast), "both runs were one form"
    said = faults(ordinary, fast, nudged)
    assert not said, "; ".join(said)


@pytest.mark.parametrize("ratio, stagger", [(3, ""), (3, "x"), (3, "y"), (4, ""), (5, "x")])
def test_the_nest_boundary_tables(monkeypatch, ratio, stagger):
    import cupy as cp
    from woof.core.nest_interp import bdy_interp1, register_nest
    reg = register_nest(nri=ratio, nrj=ratio, i_parent_start=7, j_parent_start=8, child_nx=60, child_ny=60,
                        parent_nx=64, parent_ny=64, stagger=stagger, wrapper="bdy")
    rng = np.random.default_rng(5)
    y, x = np.mgrid[:reg.nyp, :reg.nxp]
    wave = [8 * np.sin(x / 5. + k) * np.cos(y / 7.) + rng.normal(size=x.shape) for k in range(40)]
    parent, child = np.float32(wave), np.float32(rng.normal(size=(40, reg.nyc, reg.nxc)) * 3)
    parent[:, :, 20:] = np.where(rng.random(parent[:, :, 20:].shape) < .5, 0, parent[:, :, 20:])    # as cloud water is

    def made(seed):
        up, down = cp.asarray(parent), cp.asarray(child)
        if seed is not None:
            noise = np.random.default_rng(seed)
            nudge(up, noise)
            nudge(down, noise)
        tables = bdy_interp1(up, down, reg, parent_dt_fp32=np.float32(17.25))
        return {f"{side} {name}": array if side in ("south", "north") else array.transpose(0, 2, 1)
                for side, pair in tables.items() for name, array in zip(("value", "tendency"), pair)}
    _judge(monkeypatch, made, "GPUWM_NEST_FAST_INTERP")


class _Surface:
    """The surface layer the scale-aware closure (km_opt=5) reads: half the domain heated, half cooled."""
    def __init__(self, ny, nx):
        import cupy as cp
        rng = np.random.default_rng(8)
        warm = np.arange(nx)[None] < nx // 2
        flat = lambda a: cp.asarray(np.broadcast_to(a, (ny, nx)) * rng.uniform(.8, 1.2, (ny, nx)), cp.float32)
        self.fields = dict(ust=flat(0.4), hfx=flat(np.where(warm, 250., -30.)), qfx=flat(np.where(warm, 1e-4, 1e-6)),
                           br=flat(np.where(warm, -.5, .1)), rmol=flat(np.where(warm, -.02, .01)), wspd=flat(6.),
                           pblh=flat(np.where(warm, 1500., 200.)), kpbl=cp.asarray(np.broadcast_to(np.where(warm, 6, 2), (ny, nx)),
                                                                                  cp.int32))

    def __getattr__(self, name):
        return None


@pytest.mark.parametrize("km_opt", [2, 3, 5])
def test_the_large_eddy_mixing(monkeypatch, km_opt):
    """A step's mixing at 200 m over a small hill, moist and rough: the turbulence energy's closure (2), the 3-D Smagorinsky
    one (3) and the scale-aware one (5), whose units run on the fast math library."""
    import cupy as cp
    from test_dynamics_fast_forms_gpu import start
    from woof.core import dycore
    from woof.core.state import DomainState

    def made(form, seed=None):
        monkeypatch.setenv("WOOF_REGIONAL_LES_FAST_LIBM", form)
        forget_compiled()
        state, cfg = start(dict(km_opt=km_opt, bl_pbl_physics=0, dx=200.0, dy=200.0, dt=1.0, hill=30.0), seed)
        blank = DomainState(cfg)
        for name, value in vars(blank).items():         # what this closure carries beside the ordinary state
            if value is not None and getattr(state, name, None) is None:
                setattr(state, name, value)
        if km_opt != 3:
            state.tke[...] = state.tke0[...] = cp.abs(state.w[1:]) + 0.05
        if km_opt == 5:
            state.physics = _Surface(*state.p.shape[1:])
        dycore.prepare_fixed_tendencies(state, cfg)
        return _host({name: array[..., 2:-2, 2:-2] for name, array in state._scratch.items()
                      if name.startswith("smag_") and getattr(array, "ndim", 0) == 3})
    ordinary, nudged, fast = made("0"), made("0", 7), made("1")
    forget_compiled()
    assert len(ordinary) >= 6 and np.abs(ordinary["smag_rth"]).max() > 0
    assert any((fast[name] != ordinary[name]).any() for name in fast), "both runs were one form"
    said = faults(ordinary, fast, nudged)
    assert not said, "; ".join(said)




@pytest.mark.parametrize("held", ["cloud", "tendency"])
def test_the_settled_cloud_water(monkeypatch, held):
    """The cloud water that Thompson 8 (the cloud) and 28 (its tendency) let settle to the ground, in a domain with a
    boundary ring, which books nothing."""
    from dataclasses import replace
    import cupy as cp
    from test_microphysics_fast_columns_gpu import start
    from woof.core import thompson_cloud_booking as booking
    state, cfg, _ = start(8)
    cfg = replace(cfg, specified=True, spec_zone=1)
    made_, shape = columns(), state.qc.shape
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a), cp.float32).reshape(shape)
    t, p, qv, dz = (f32(a) for a in (made_["t"], made_["p"], made_["qv"], np.diff(made_["z_interface"], axis=0)))
    rng = np.random.default_rng(4)
    cloud = np.where(rng.random(shape) < .4, 10.0 ** rng.uniform(-7, -2.7, shape), 0.0)
    gone = 1 - rng.choice([0, 1e-3, 1e-2, .3], shape[1:]) * rng.random(shape)

    def made(seed):
        full, less = f32(cloud), f32(cloud * gone)
        if seed is not None:
            nudge(full, np.random.default_rng(seed))
        state.scratch(shape[1:], booking.CLOUDNC_SLOT)[...] = 0.5
        before = booking.cloud_column_water(full, t, p, qv, dz)
        if held == "cloud":
            total, call = booking.book_settled_cloud(state, cfg, before, less, t, p, qv, dz)
        else:
            total, call = booking.book_settled_cloud_tendency(state, cfg, before, less, 0.25, t, p, qv, dz)
        assert not call[0].any() and not call[:, -1].any() and float(call.max()) > 0.01
        return {"column": before.copy(), "settled": call.copy(), "total": total.copy()}
    _judge(monkeypatch, made, "WOOF_THOMPSON_F32")


def test_the_aerosol_diagnostics(monkeypatch):
    """Optical depth, its slope with wavelength, and the two means of WRF's number aerosols (aer_opt = 3)."""
    import cupy as cp
    from woof import wrf_exact
    from woof.core.wrf_stock_aer3 import optics_device
    made_ = columns()
    rng, across = np.random.default_rng(6), lambda a: np.ascontiguousarray(np.asarray(a, np.float32).reshape(a.shape[0], -1).T)
    air = [across(a) for a in (made_["p"], made_["t"], made_["qv"], np.diff(made_["z_interface"], axis=0))]
    number = [np.float32(10.0 ** rng.uniform(low, high, air[0].shape)) for low, high in ((6, 9.7), (2, 7))]

    def made(exact, seed=None):
        monkeypatch.setattr(wrf_exact, "ENABLED", exact)
        given = [cp.asarray(a) for a in (*air, *number)]
        if seed is not None:
            for array in given[3:]:
                nudge(array, np.random.default_rng(seed))
        _, _, found = optics_device(*given)
        return _host({name: found[n].reshape(made_["p"].shape[1:]) for n, name in enumerate(("ssa", "asy", "aod", "angstrom"))})
    ordinary, nudged, fast = made(True), made(True, 7), made(False)
    assert ordinary["aod"].max() > 0.3 and np.ptp(ordinary["angstrom"]) > 0.1
    assert any((fast[name] != ordinary[name]).any() for name in fast), "both runs were one form"
    said = faults(ordinary, fast, nudged)
    assert not said, "; ".join(said)


@pytest.mark.parametrize("version", ["wrf_461", "wrf_39_noaa"])
def test_the_hailstones(monkeypatch, version):
    """Real storm columns, each made 32 times warmer or colder, wetter or drier, with more or less lift: the stones of a
    plain run against the launch over every column in WRF's binary64 words.

    One stone may part by millimetres when its last bit picks wet or dry growth, in either form, so what is judged beside
    the size of a nudge's own scatter is the mean over all of them."""
    from pathlib import Path
    import cupy as cp
    from woof.core import hail
    held = np.load(Path(__file__).parent / "data/oracles/hailcast/real_columns.npz")
    rng, times = np.random.default_rng(9), 32
    profiles = np.repeat(held["profiles"].astype(np.float64), times, axis=1)          # (11, column, level)
    n, nz = profiles.shape[1:]
    each = lambda low, high: rng.uniform(low, high, (n, 1))
    profiles[0] += each(-1.5, 1.5)                      # temperature, vapour, cloud and rain water, updraft
    profiles[4] *= each(.9, 1.05)
    profiles[5:10] *= each(.5, 1.5)
    profiles[10] *= each(.7, 1.3)
    ground, lasted = np.repeat(held["ht"], times), np.repeat(held["wdur"], times)

    def made(switches, seed=None):
        for name, value in switches.items():
            monkeypatch.setenv(name, value)
        forget_compiled()
        given = [cp.asarray(np.ascontiguousarray(p.T), cp.float32) for p in profiles]
        if seed is not None:
            nudge(given[0], np.random.default_rng(seed))
        out = [cp.zeros(n, cp.float32) for _ in range(9)]
        listing = cp.zeros(n, cp.float32) if switches["WOOF_FAST_DEFAULTS"] == "1" else None
        hail.launch_hailcast(version, given, cp.asarray(ground, cp.float32), cp.asarray(lasted, cp.float32), out, n, 1, nz,
                             cp.zeros(hail.workspace_shape(nz, n), cp.float32), listing=listing)
        return np.stack([cp.asnumpy(a).astype(np.float64) for a in out])
    plain = {"WOOF_FAST_DEFAULTS": "1", "WOOF_BINARY32": "1", "ARWEN_PLUS": "1"}
    words = {"WOOF_FAST_DEFAULTS": "0", "WOOF_BINARY32": "0", "ARWEN_PLUS": "0"}
    ordinary, fast = made(words), made(plain)
    nudged = [made(words, seed) for seed in (7, 8, 9, 10)]
    forget_compiled()
    stones, others = ordinary[:5], np.stack([a[:5] for a in nudged])
    assert (stones > 5).sum() > 200 and (fast[:5] != stones).any()
    scatter = np.sqrt(((others - stones) ** 2).mean())
    apart, shift = np.sqrt(((fast[:5] - stones) ** 2).mean()), (fast[:5] - stones).mean()
    noise = (fast[:5] - stones).mean(0).std() / np.sqrt(n)          # of the mean, over columns
    print(f"{version}: mean stone {stones.mean():.3f} mm, a nudge scatters {scatter:.4f}, the fast form {apart:.4f}, mean {shift:+.5f} "
          f"+- {noise:.5f}; landed {(stones > 0).mean():.4f} and {(fast[:5] > 0).mean():.4f}")
    assert apart < max(3 * scatter, 0.02) and abs(shift) < max(3 * noise, 0.002), "the fast stones are other stones"

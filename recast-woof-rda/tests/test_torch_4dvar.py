"""4D-Var with a PyTorch forecast model (woof_rda.torch_model), on a small toy model and grid on the CPU.

THE BREAKAGES THESE PREVENT:
  - a model whose backward is not the derivative of its forward minimising a wrong cost: the gradient check passes
    on the model's true backward and FAILS on a deliberately wrong one (the same forward, a backward scaled by 1.5);
  - an increment appearing with no observation (zero in, zero out), and two runs giving different gradients;
  - the torch door reaching the rest of the package: importing the command line does not import torch.
The real model (WeatherNext 2) is checked the same way by the run's own receipt.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from woof_rda.torch_model import CallableModel, StateSchema, regular_grid, run_torch_4dvar  # noqa: E402

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
LEVEL_KEYS = ("temperature", "geopotential", "u_component_of_wind", "v_component_of_wind", "specific_humidity")
SURFACE_KEYS = ("2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind")
T0 = "2023-03-31T09:00:00Z"
T0_S = 1680253200


def _schema(ny=19, nx=36):
    lat, lon = regular_grid(ny, nx)
    return StateSchema(level_keys=LEVEL_KEYS, surface_keys=SURFACE_KEYS, static_keys=("geopotential_at_surface",),
                       levels_hpa=tuple(float(p) for p in LEVELS), lat_deg=lat, lon_deg=lon, time_step_s=21600)


def _frame(sch, shift=0.0):
    lat, lon = np.deg2rad(sch.lat_deg), np.deg2rad(sch.lon_deg)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    p = np.asarray(LEVELS, dtype=np.float64)[:, None, None]
    T = 220.0 + 68.0 * (p / 1000.0) ** 0.3 - 20.0 * np.sin(la) ** 2 + shift * np.cos(lo)
    z = 287.0 * 250.0 * np.log(1013.0 / p) + 0.0 * la
    u = 20.0 * np.cos(la) * (1.0 - p / 1000.0) + 5.0 + shift * np.sin(lo)
    v = 2.0 * np.sin(lo) + 0.0 * p
    q = 0.012 * (p / 1000.0) ** 3 * np.cos(la) ** 2
    f = {"temperature": T, "geopotential": z, "u_component_of_wind": u, "v_component_of_wind": v,
         "specific_humidity": q, "2m_temperature": T[-1] + 2.0, "mean_sea_level_pressure": 101300.0 + 500.0 * np.cos(2 * la),
         "10m_u_component_of_wind": 0.7 * u[-1], "10m_v_component_of_wind": 0.7 * v[-1]}
    return {k: np.asarray(a, dtype=np.float64)[None] for k, a in f.items()}


def _static(sch):
    la, lo = np.meshgrid(np.deg2rad(sch.lat_deg), np.deg2rad(sch.lon_deg), indexing="ij")
    return {"geopotential_at_surface": 9.81 * 500.0 * np.maximum(0.0, np.sin(2 * lo) * np.cos(la))}


def toy_step(frames, valid_time_s):
    prev, cur = frames
    out = {}
    for k, x in cur.items():
        adv = torch.roll(x, 1, dims=-1)
        out[k] = x + 0.3 * (adv - x) + 0.1 * (x - prev[k]) + 0.02 * x.std() * torch.tanh((x - x.mean()) / x.std())
    return out


class _ScaledBackward(torch.autograd.Function):
    """The identity forward with a backward 1.5 times too large: a wrong adjoint."""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return 1.5 * g


def wrong_step(frames, valid_time_s):
    return {k: _ScaledBackward.apply(x) for k, x in toy_step(frames, valid_time_s).items()}


def _write_obs(folder: Path, sch, seed=7):
    rng = np.random.default_rng(seed)
    bg = _frame(sch, shift=0.0)
    lat_g, lon_g = sch.lat_deg, sch.lon_deg

    def at(key, lat, lon, k=None):
        i = np.abs(lat_g[None] - lat[:, None]).argmin(1)
        j = np.abs(((lon_g[None] - lon[:, None]) + 180) % 360 - 180).argmin(1)
        a = bg[key][0]
        return a[k, i, j] if k is not None else a[i, j]

    def common(n, prefix):
        lat = rng.uniform(-70, 70, n)
        lon = rng.uniform(0, 360, n)
        epoch = T0_S + rng.uniform(0, 6 * 3600, n)
        st = np.array([f"{prefix}{i % 40:03d}" for i in range(n)])
        wh = np.array([int(s[-3:]) % 4 == 0 for s in st])
        return lat, lon, epoch, st, wh

    n = 400
    lat, lon, ep, st, wh = common(n, "R")
    kk = rng.integers(0, len(LEVELS), n)
    p = np.asarray(LEVELS, dtype=np.float64)[kk] * 100.0
    np.savez(folder / "global_raob.npz", lat=lat, lon=lon, p_pa=p, z_m=np.full(n, np.nan),
             T_k=at("temperature", lat, lon, kk) + 1.0 + rng.normal(0, 0.5, n),
             qv=at("specific_humidity", lat, lon, kk) + 1e-6,
             u=at("u_component_of_wind", lat, lon, kk) + 2.0 + rng.normal(0, 1, n),
             v=at("v_component_of_wind", lat, lon, kk) - 1.0 + rng.normal(0, 1, n), epoch=ep, station=st,
             split_withheld=wh)
    lat, lon, ep, st, wh = common(n, "A")
    kk = rng.integers(2, 10, n)
    p = np.asarray(LEVELS, dtype=np.float64)[kk] * 100.0
    np.savez(folder / "global_aircraft.npz", lat=lat, lon=lon, p_pa=p, T_k=at("temperature", lat, lon, kk) + 1.0,
             u=at("u_component_of_wind", lat, lon, kk) + 3.0, v=at("v_component_of_wind", lat, lon, kk), epoch=ep,
             station=st, split_withheld=wh)
    lat, lon, ep, st, wh = common(n, "S")
    elev = np.zeros(n)
    np.savez(folder / "global_sfc.npz", lat=lat, lon=lon, elev_m=elev,
             psfc_pa=at("mean_sea_level_pressure", lat, lon) + 150.0, T2m_k=at("2m_temperature", lat, lon) + 1.0,
             qv2m=np.full(n, 0.008), u10=at("10m_u_component_of_wind", lat, lon) + 1.0,
             v10=at("10m_v_component_of_wind", lat, lon), epoch=ep, station=st, split_withheld=wh)
    lat, lon, ep, st, wh = common(n, "W")
    p = np.full(n, 30000.0)
    np.savez(folder / "global_satwnd.npz", lat=lat, lon=lon, p_pa=p, u=at("u_component_of_wind", lat, lon, 5) + 2.0,
             v=at("v_component_of_wind", lat, lon, 5), epoch=ep, station=st, split_withheld=wh)
    e = np.zeros(0)
    np.savez(folder / "global_gpsro.npz", lat=e, lon=e, z_m=e, p_pa=e, N_obs=e, epoch=e, station=np.array([], dtype="<U4"),
             split_withheld=np.zeros(0, dtype=bool))


SMALL_B = {"syn_nodes": 162, "syn_L_km": 1500.0, "meso_nodes": 642, "meso_L_km": 900.0}


def _run(tmp_path, step, **kw):
    sch = _schema()
    obs = tmp_path / "obs"
    obs.mkdir()
    _write_obs(obs, sch)
    m = CallableModel(step, sch, n_history=1, dtype=torch.float64, name="toy")
    f12, f6 = _frame(sch, -1.0), _frame(sch, -0.5)
    return run_torch_4dvar(m, static=_static(sch), history=[f6], background_from=[f12, f6], start=T0, window_hours=6,
                           obs_dir=obs, out_dir=tmp_path / "out", max_iters=kw.pop("max_iters", 4),
                           b_options=SMALL_B, log=lambda *a: None, **kw)


def test_true_backward_passes_and_cost_falls(tmp_path):
    r = _run(tmp_path, toy_step)
    assert r["gradient_check"]["passed"], r["gradient_check"]
    s = r["solver"]
    assert s["J_final"] < s["J_init"]
    assert r["zero_in_zero_out"]["passed"]
    assert r["repeat"]["J_equal"] and r["repeat"]["gradient_equal"]
    fams = r["observations"]["assimilated"]
    assert {"global_raob", "global_aircraft", "global_sfc", "global_satwnd"} <= set(fams)
    tab = r["withheld"]["table"]
    assert tab and all(row["n"] > 0 for row in tab)
    assert (tmp_path / "out" / "analysis.nc").is_file() and (tmp_path / "out" / "analysis_end.nc").is_file()
    from woof_rda.torch_model.maps import draw

    made = draw(tmp_path / "out", tmp_path / "maps")
    assert len(made) == 9 and all(Path(m).stat().st_size > 0 for m in made)


def test_near_surface_increments_are_read_at_the_ground():
    """2 m temperature and 10 m wind take the increment at the ground, linear in log pressure between the levels
    either side of the surface pressure: over ground at about 3 km (surface pressure near 670 hPa in the toy's
    isothermal 250 K atmosphere) that is between the 700 and 600 hPa levels, not the 1000 hPa level; at sea level it
    is the 1000 hPa level. The surface pressure is where the geopotential profile meets the ground: exact for the
    isothermal profile, and independent of the sea-level pressure. The read takes the layer's virtual temperature
    (1.2.9), so the toy's temperatures are set to those of its isothermal geopotential here."""
    from woof_rda.torch_model.background_error import IncrementMap
    from woof_rda.torch_model.grid_obs import GridTables

    sch = _schema()
    xb = {k: torch.as_tensor(a) for k, a in _frame(sch).items()}
    xb["temperature"] = torch.full_like(xb["temperature"], 250.0)
    xb["specific_humidity"] = torch.zeros_like(xb["specific_humidity"])
    static = _static(sch)
    static["geopotential_at_surface"] = np.zeros_like(static["geopotential_at_surface"])
    static["geopotential_at_surface"][5, 7] = 9.81 * 3000.0
    tables = GridTables(sch)
    inc = IncrementMap(tables, sch, xb, static)
    nz, nc = tables.nz, tables.n_cells
    dT = torch.arange(nz, dtype=torch.float64)[:, None].repeat(1, nc)     # level index as the increment, ground up
    zero = torch.zeros((nz, nc), dtype=torch.float64)
    out = inc({"T": dT, "u": dT, "v": zero, "qv": zero, "p_sfc": torch.zeros(nc, dtype=torch.float64)})
    t2 = out["2m_temperature"][0]
    assert float(t2[0, 0]) == 0.0                                          # sea level: the 1000 hPa level
    x = float(t2[5, 7])                                                    # level index at the ground, interpolated
    lo, hi = int(np.floor(x)), int(np.floor(x)) + 1
    assert tables.p_pa[lo] == 70000.0 and tables.p_pa[hi] == 60000.0, (x, tables.p_pa[lo], tables.p_pa[hi])
    ps = 101300.0 * np.exp(-9.81 * 3000.0 / (287.0 * 250.0))                # the toy profile z = R 250 K ln(1013 hPa / p)
    w = np.log(70000.0 / ps) / np.log(70000.0 / 60000.0)
    assert abs(x - (lo + w)) < 1e-9, (x, lo + w)
    assert float(out["10m_u_component_of_wind"][0][5, 7]) == x
    xb2 = dict(xb, mean_sea_level_pressure=xb["mean_sea_level_pressure"] - 3000.0)   # the sea-level pressure is not read
    out2 = IncrementMap(tables, sch, xb2, static)({"T": dT, "u": dT, "v": zero, "qv": zero,
                                                    "p_sfc": torch.zeros(nc, dtype=torch.float64)})
    assert torch.equal(out2["2m_temperature"], out["2m_temperature"])


def test_wrong_backward_fails_the_check(tmp_path):
    r = _run(tmp_path, wrong_step, max_iters=0)
    assert r["gradient_check"]["passed"] is False
    worst = [d["best_centred_ratio"] for d in r["gradient_check"]["directions"]]
    assert any(abs(x - 1.0) > 0.05 for x in worst), worst


def test_cli_import_does_not_import_torch():
    code = "import sys, woof_rda.cli; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_table_rows_are_known():
    from woof_rda.torch_model import load_model_table, model_row

    rows = load_model_table()["rows"]
    assert "weathernext-community/weathernext2-mini" in rows
    assert model_row("weathernext2-mini")["name"] == "weathernext-community/weathernext2-mini"


class _EdgeUpdate(torch.nn.Module):
    """A small module shaped like a graph network's edge update: per-edge messages from gathered node states."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.w_e = torch.nn.Parameter(torch.randn(4, 6, generator=g, dtype=torch.float64))
        self.w_s = torch.nn.Parameter(torch.randn(5, 6, generator=g, dtype=torch.float64))

    def forward(self, edge_states, sender_states, senders, scale):
        projected = sender_states @ self.w_s
        messages = torch.tanh(edge_states @ self.w_e + projected[:, senders]) * scale
        return messages, projected


def _edge_case():
    g = torch.Generator().manual_seed(4)
    edges = torch.randn(1, 23, 4, generator=g, dtype=torch.float64, requires_grad=True)
    nodes = torch.randn(1, 7, 5, generator=g, dtype=torch.float64, requires_grad=True)
    senders = torch.randint(0, 7, (23,), generator=g)
    weights = torch.randn(1, 23, 6, generator=g, dtype=torch.float64)
    return edges, nodes, senders, weights


def test_rows_at_a_time_recompute_matches_the_module():
    """A row-wise module recomputed a few rows at a time gives the module's values and gradients; a split that
    leaves out a row-indexed argument is refused instead of mixing rows."""
    from woof_rda.torch_model.models import _checkpoint_forward

    plain, chunked = _EdgeUpdate(), _EdgeUpdate()
    _checkpoint_forward(chunked, {"edge_states": -2, "senders": -1}, (0,), rows=5)
    results = []
    for module in (plain, chunked):
        edges, nodes, senders, weights = _edge_case()
        messages, projected = module(edges, nodes, senders, 0.7)
        assert messages.shape == (1, 23, 6) and projected.shape == (1, 7, 6)
        (messages * weights).sum().backward()
        results.append((messages.detach(), edges.grad, nodes.grad, module.w_e.grad, module.w_s.grad))
    for a, b in zip(*results):
        assert torch.allclose(a, b, rtol=0, atol=1e-13), float((a - b).abs().max())
    with torch.no_grad():
        edges, nodes, senders, _ = _edge_case()
        assert torch.equal(chunked(edges, nodes, senders, 0.7)[0], plain(edges, nodes, senders, 0.7)[0])
    wrong = _EdgeUpdate()
    _checkpoint_forward(wrong, {"edge_states": -2, "sender_states": -2}, (0,), rows=5)
    edges, nodes, senders, _ = _edge_case()
    with pytest.raises(ValueError, match="rows"):
        wrong(edges, nodes, senders, 0.7)

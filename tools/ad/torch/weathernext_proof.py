# SPDX-License-Identifier: Apache-2.0
"""A real WOOF-ArWen domain started from a WeatherNext 2 frame, with the gradient taken back to the frame (the card proof).

    python tools/ad/torch/weathernext_proof.py --case CASE_DIR --frame FRAME.npz --config WN2_DIR --out OUT

``CASE_DIR`` is a WRF-input folder (``wrfinput_d01``, ``wrfbdy_d01``, ``namelist.input``); ``FRAME.npz`` holds one
WeatherNext 2 frame valid at the case's start (the feature extractor's physical fields by long name, latitude south
to north, longitude east from 0); ``WN2_DIR`` holds the checkpoint's ``config.json`` (the frame's layout is read from
it with Transformers; no Hub contact).  It checks the map against the case's own hydrostatic state, runs the
engine ``--steps`` steps from the mapped frame, takes the gradient of the mean low-level potential temperature in a
central box back through the engine's native adjoint and the map to the frame, checks that gradient against
central differences of whole forward runs, and writes ``receipt.json`` and three PNG maps to ``OUT``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_frame(path, layout, device, torch, keys=None):
    """The frame's fields as float64 tensors [1, L, Y, X] / [1, Y, X] (leading size-1 axes dropped first)."""
    nl = len(layout.levels_hpa)
    out = {}
    with np.load(path) as z:
        for k in z.files:
            if keys is not None and k not in keys:
                continue
            a = np.asarray(z[k])
            while a.ndim > 2 and a.shape[0] == 1 and a.shape[-2:] == layout.shape and a.ndim > (3 if a.shape[1] == nl else 2):
                a = a[0]
            if a.shape[-2:] != layout.shape or a.ndim not in (2, 3):
                continue
            out[k] = torch.as_tensor(a[None].astype(np.float64), device=device)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--config", required=True, help="the WeatherNext 2 checkpoint folder (its config.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--slots", type=int, default=None)
    ap.add_argument("--box", type=int, default=64, help="side of the central target box (points)")
    ap.add_argument("--levels", type=int, default=10, help="lowest model levels in the target")
    ap.add_argument("--h", default="1,0.5,0.25", help="central-difference steps along the check direction")
    ap.add_argument("--spinup", type=int, default=0,
                    help="engine steps from the case's start before the window (1 keeps the radiation call out of it)")
    ap.add_argument("--map-device", default="cpu",
                    help="where the frame and the map live (cpu leaves the whole card to the engine's adjoint)")
    a = ap.parse_args(argv)

    import cupy as cp
    import torch
    from woof.ad.regional.cases import build_case, real_case
    from woof.ad.torch import EngineModel
    from woof.ad.torch.weathernext import (ArwenGeometry, FrameLayout, WeatherNextMap, FIELDS, LONG_NAMES)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    case = pathlib.Path(a.case)
    rec = {"case": str(case), "wrfinput_sha256": sha256(case / "wrfinput_d01"), "frame": a.frame,
           "frame_sha256": sha256(a.frame), "steps": a.steps, "slots": a.slots, "spinup": a.spinup,
           "adjoint_precision": __import__("os").environ.get("WOOF_AD_GRAD_PREC", "f64")}
    T, Z, U, V, Q = (LONG_NAMES[k] for k in ("T", "Z", "U", "V", "Q"))

    try:
        from transformers import WeatherNext2Config
        config = WeatherNext2Config.from_pretrained(a.config, local_files_only=True)
        layout = FrameLayout.from_config(config)
        rec["layout_from"] = f"transformers {__import__('transformers').__version__} WeatherNext2Config"
    except ImportError:   # the same keys, read from the checkpoint's config.json without Transformers
        import types
        config = types.SimpleNamespace(**json.loads((pathlib.Path(a.config) / "config.json").read_text()))
        layout = FrameLayout.from_config(config)
        rec["layout_from"] = "config.json"
    rec["layout"] = {"levels_hpa": layout.levels_hpa, "shape": layout.shape, "level_keys": layout.level_keys,
                     "surface_keys": layout.surface_keys}

    t0 = time.perf_counter()
    from woof.ad.regional import session
    session.attach()                       # before the first engine call in the process, as the adapter needs
    state, cfg = build_case(real_case(case, a.spinup))
    geom = ArwenGeometry.from_case(state, cfg, case / "wrfinput_d01")
    dev = torch.device("cuda", int(cp.cuda.Device().id))
    mdev = torch.device(a.map_device)
    mapping = WeatherNextMap(layout, geom, device=mdev)
    model = EngineModel("arwen-regional", state, cfg, inputs=FIELDS, outputs=("thp", "u", "v", "qv", "w"),
                        steps=a.steps, slots=a.slots)
    del state
    rec["setup_s"] = round(time.perf_counter() - t0, 2)
    nz, ny, nx = geom.shape
    rec["domain"] = {"nz": nz, "ny": ny, "nx": nx, "margin": geom.margin, "hypsometric_opt": geom.hypsometric_opt,
                     "use_theta_m": geom.use_theta_m, "p_top": geom.p_top,
                     "frame_points_inside": int(mapping.support.sum()),
                     "frame_levels_below_top": int(mapping.level_support.sum())}

    frame = load_frame(a.frame, layout, mdev, torch, keys=(T, Z, U, V, Q, LONG_NAMES["MSL"]))
    layout.check(frame)
    rec["frame_keys"] = sorted(frame)

    # 1. the map's conventions against the case's own state (HRRR through WRF real), all on the card
    bg = model.initial(torch.float64)
    bgm = {k: v.to(mdev) for k, v in bg.items()}
    with torch.no_grad():
        col = mapping.columns({k: bgm[k] for k in FIELDS})
        theta = bgm["thp"].reshape(nz, -1) + mapping.thb
        if geom.use_theta_m:
            theta = theta / (1 + 1.608 * col["qv"])
        mu = mapping.mub + bgm["mup"].reshape(-1)
        phi_h = mapping._geopotential(mu, theta, col["qv"], col["p_half"])
        dphi = (phi_h - col["phi"]).abs().max().item() / 9.81
        from netCDF4 import Dataset
        with Dataset(str(case / "wrfinput_d01")) as d:
            psfc = torch.as_tensor(np.asarray(d["PSFC"][0], dtype=np.float64).reshape(-1), device=mdev)
        dps = (col["ps"] - psfc).abs()
        back = mapping.from_arwen({k: bgm[k] for k in FIELDS})
        sup = mapping.support
        lev = {p: list(layout.levels_hpa).index(p) for p in (850.0, 500.0, 250.0) if p in layout.levels_hpa}
        conv = {}
        for key, name in ((T, "T"), (Z, "Z"), (U, "U"), (V, "V")):
            for p, k in lev.items():
                hrrr = back[key][0, k][sup]
                wn2 = frame[key][0, k][sup]
                ok = torch.isfinite(hrrr)
                diff = (hrrr - wn2)[ok]
                corr = torch.corrcoef(torch.stack((hrrr[ok], wn2[ok])))[0, 1].item()
                conv[f"{name}{int(p)}"] = {"rms_hrrr_minus_wn2": round(diff.pow(2).mean().sqrt().item(), 4),
                                           "mean": round(diff.mean().item(), 4), "corr": round(corr, 4)}
    rec["checks"] = {"hydrostatic_php_max_m": round(dphi, 4),
                     "surface_pressure_vs_PSFC_Pa": {"max": round(dps.max().item(), 2),
                                                     "mean": round(dps.mean().item(), 2)},
                     "case_on_frame_grid_vs_wn2": conv}
    hp = col["p_half"].reshape(nz, ny, nx).mean((1, 2)).cpu().numpy()   # mean half-level pressure, for the maps
    del back, col, phi_h, theta, mu
    torch.cuda.empty_cache()
    print(json.dumps(rec["checks"], indent=1), flush=True)

    # 2. the map's own dot test at the real shapes (float64, on the card)
    gen = torch.Generator(device=mdev).manual_seed(7)
    leaves = {k: frame[k].clone() for k in (T, Z, U, V, Q)}
    dirs = {T: 0.5, Z: 20.0, U: 0.5, V: 0.5}
    dx = {k: torch.randn(v.shape, generator=gen, device=mdev, dtype=v.dtype) * dirs[k] for k, v in leaves.items()
          if k != Q}
    dx[Q] = leaves[Q] * 0.05 * torch.randn(leaves[Q].shape, generator=gen, device=mdev, dtype=torch.float64)
    keys = list(leaves)
    y, jdx = torch.func.jvp(lambda *t: mapping.to_arwen({**frame, **dict(zip(keys, t))}),
                            tuple(leaves[k] for k in keys), tuple(dx[k] for k in keys))
    dy = {k: torch.randn(v.shape, generator=gen, device=mdev, dtype=v.dtype) for k, v in y.items()}
    req = {k: v.clone().requires_grad_(True) for k, v in leaves.items()}
    yy = mapping.to_arwen({**frame, **req})
    g = torch.autograd.grad(sum((yy[k] * dy[k]).sum() for k in yy), [req[k] for k in keys])
    lhs = sum((jdx[k] * dy[k]).sum() for k in jdx).item()
    rhs = sum((gi * dx[k]).sum() for gi, k in zip(g, keys)).item()
    rec["map_dot_real_shape"] = {"jvp_dot_dy": lhs, "dx_dot_vjp": rhs, "rel": abs(lhs - rhs) / abs(lhs)}
    del y, jdx, yy, g, req, dx, dy
    torch.cuda.empty_cache()               # PyTorch's cached blocks back to the card, for the engine's CuPy pool
    print("map dot at the real shape", rec["map_dot_real_shape"], flush=True)

    # 3. the window from the mapped frame, its gradient back to the frame
    b0, b1 = (ny - a.box) // 2, (ny + a.box) // 2
    c0, c1 = (nx - a.box) // 2, (nx + a.box) // 2

    def J(end):
        return end["thp"][: a.levels, b0:b1, c0:c1].mean()

    for k in (T, Z, U, V, Q):
        leaves[k] = frame[k].clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    def card(fields):
        return {k: v.to(dev) for k, v in fields.items()}

    start = card(mapping.to_arwen({**frame, **leaves}))
    end = model(start)
    j0 = J(end)
    t_fwd = time.perf_counter() - t0
    torch.cuda.empty_cache()
    cp.get_default_memory_pool().free_all_blocks()
    t0 = time.perf_counter()
    j0.backward()
    torch.cuda.synchronize()
    t_bwd = time.perf_counter() - t0
    grad = {k: leaves[k].grad.detach() for k in (T, Z, U, V, Q)}
    rec["window"] = {"J_mean_low_theta_perturbation_K": j0.item(), "forward_s": round(t_fwd, 2),
                     "backward_s": round(t_bwd, 2), "engine_last": model.last,
                     "grad_nonzero_frame_points": int((grad[T][0].abs().sum(0) > 0).sum().item()),
                     "end_w_max": end["w"].abs().max().item(),
                     "end_finite": bool(all(torch.isfinite(v).all().item() for v in end.values()))}
    print("window", rec["window"], flush=True)

    # 4. the gradient against central differences of whole forward runs, along a smooth direction near the box
    lat = torch.as_tensor(layout.lat_deg, device=mdev)[:, None]
    lon = torch.as_tensor(layout.lon_deg, device=mdev)[None, :]
    clat, clon = float(geom.lat[ny // 2, nx // 2]), float(np.mod(geom.lon[ny // 2, nx // 2], 360))
    blob = torch.exp(-((lat - clat) ** 2 + ((lon - clon) * np.cos(np.radians(clat))) ** 2) / (2 * 1.0 ** 2))
    prof = torch.as_tensor([1.0 if p >= 500 else 0.3 for p in layout.levels_hpa], device=mdev,
                           dtype=torch.float64)[:, None, None]
    d = {T: (1.0 * prof * blob)[None], U: (1.0 * prof * blob)[None], V: (-0.5 * prof * blob)[None],
         Z: (30.0 * prof * blob)[None], Q: (0.05 * prof * blob)[None] * frame[Q]}
    slope = sum((grad[k] * d[k]).sum() for k in d).item()
    fd = []
    with torch.no_grad():
        for h in (float(x) for x in a.h.split(",")):
            jp = J(model(card(mapping.to_arwen({**frame, **{k: frame[k] + h * d[k] for k in d}})))).item()
            jm = J(model(card(mapping.to_arwen({**frame, **{k: frame[k] - h * d[k] for k in d}})))).item()
            fd.append({"h": h, "central": (jp - jm) / (2 * h), "rel_to_gradient": ((jp - jm) / (2 * h) - slope) / slope})
    rec["gradient_check"] = {"grad_dot_direction": slope, "central_differences": fd}
    print("gradient check", rec["gradient_check"], flush=True)

    # 5. the HRRR start's window, for the maps
    with torch.no_grad():
        end_bg = model({k: bg[k] for k in FIELDS})
    rec["memory"] = {"torch_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                     "cupy_pool_total_mib": round(cp.get_default_memory_pool().total_bytes() / 2**20)}

    # maps
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k_low, k_mid = int(np.argmin(abs(hp - 85000))), int(np.argmin(abs(hp - 50000)))
    lat2, lon2 = geom.lat, geom.lon
    start_np = {k: v.detach().cpu().numpy() for k, v in start.items()}
    bg_np = {k: v.detach().cpu().numpy() for k, v in bg.items()}

    def speed(f, k):
        u = 0.5 * (f["u"][k, :, 1:] + f["u"][k, :, :-1])
        v = 0.5 * (f["v"][k, 1:, :] + f["v"][k, :-1, :])
        return np.hypot(u, v)

    def outline(ax, box=True):
        ax.plot(np.r_[lon2[0], lon2[:, -1], lon2[-1, ::-1], lon2[::-1, 0]],
                np.r_[lat2[0], lat2[:, -1], lat2[-1, ::-1], lat2[::-1, 0]], "k-", lw=0.8)
        if box:
            bl, bt = lon2[b0:b1, c0:c1], lat2[b0:b1, c0:c1]
            ax.plot(np.r_[bl[0], bl[:, -1], bl[-1, ::-1], bl[::-1, 0]],
                    np.r_[bt[0], bt[:, -1], bt[-1, ::-1], bt[::-1, 0]], "m--", lw=0.8)

    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    th_w = start_np["thp"][k_low] + 300
    th_h = bg_np["thp"][k_low] + 300
    rows = [(f"potential temperature, model level {k_low} (~{hp[k_low] / 100:.0f} hPa), K", th_h, th_w, "RdYlBu_r"),
            (f"wind speed, model level {k_mid} (~{hp[k_mid] / 100:.0f} hPa), m/s", speed(bg_np, k_mid),
             speed(start_np, k_mid), "viridis")]
    for r, (title, hrrr, wn2, cmap) in enumerate(rows):
        lo, hi = np.percentile(np.r_[hrrr.ravel(), wn2.ravel()], [1, 99])
        for cidx, (name, f) in enumerate((("HRRR start (case's wrfinput)", hrrr), ("WeatherNext 2 0.25 deg mapped", wn2))):
            m = axs[r, cidx].pcolormesh(lon2, lat2, f, vmin=lo, vmax=hi, cmap=cmap, shading="auto")
            axs[r, cidx].set_title(f"{name}\n{title}", fontsize=9)
            fig.colorbar(m, ax=axs[r, cidx], shrink=0.8)
            outline(axs[r, cidx], False)
        dlim = np.percentile(abs(wn2 - hrrr), 99)
        m = axs[r, 2].pcolormesh(lon2, lat2, wn2 - hrrr, vmin=-dlim, vmax=dlim, cmap="RdBu_r", shading="auto")
        axs[r, 2].set_title(f"WeatherNext 2 minus HRRR\n{title}", fontsize=9)
        fig.colorbar(m, ax=axs[r, 2], shrink=0.8)
    fig.suptitle(f"storm192 3 km WOOF-ArWen domain, start {cfg.start_time if hasattr(cfg, 'start_time') else ''}: "
                 "the WeatherNext 2 frame through woof.ad.torch.weathernext", fontsize=11)
    fig.savefig(out / "1-start.png", dpi=110)
    plt.close(fig)

    # gradient on the frame grid, around the domain
    jj = np.nonzero((layout.lat_deg > lat2.min() - 2) & (layout.lat_deg < lat2.max() + 2))[0]
    lonm = np.mod(lon2, 360)
    ii = np.nonzero((layout.lon_deg > lonm.min() - 2) & (layout.lon_deg < lonm.max() + 2))[0]
    glat, glon = layout.lat_deg[jj], layout.lon_deg[ii] - 360
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    panels = [(T, 850.0, "dJ/dT", "K^-1"), (T, 500.0, "dJ/dT", "K^-1"), (Q, 850.0, "dJ/dq", "(kg/kg)^-1"),
              (U, 850.0, "dJ/du (east)", "(m/s)^-1"), (V, 850.0, "dJ/dv (north)", "(m/s)^-1"),
              (Z, 850.0, "dJ/dZ", "(m2/s2)^-1")]
    for ax, (key, p, name, unit) in zip(axs.ravel(), panels):
        f = grad[key][0, list(layout.levels_hpa).index(p)].cpu().numpy()[np.ix_(jj, ii)]
        lim = np.abs(f).max() or 1.0
        m = ax.pcolormesh(glon, glat, f, vmin=-lim, vmax=lim, cmap="RdBu_r", shading="nearest")
        ax.set_title(f"{name} at {int(p)} hPa on the WeatherNext 2 0.25 deg grid ({unit})", fontsize=9)
        fig.colorbar(m, ax=ax, shrink=0.8)
        outline(ax)
    fig.suptitle(f"Gradient of J = mean potential temperature, lowest {a.levels} levels, magenta box, after "
                 f"{a.steps} steps ({a.steps * float(cfg.dt) / 60:.0f} min), through the native adjoint and the map",
                 fontsize=11)
    fig.savefig(out / "2-gradient-on-frame.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    e_w = end["thp"].detach().cpu().numpy()[k_low] + 300
    e_h = end_bg["thp"].detach().cpu().numpy()[k_low] + 300
    lo, hi = np.percentile(np.r_[e_w.ravel(), e_h.ravel()], [1, 99])
    for ax, (name, f) in zip(axs[:2], (("from the HRRR start", e_h), ("from the WeatherNext 2 start", e_w))):
        m = ax.pcolormesh(lon2, lat2, f, vmin=lo, vmax=hi, cmap="RdYlBu_r", shading="auto")
        ax.set_title(f"potential temperature level {k_low} after {a.steps} steps, {name} (K)", fontsize=9)
        fig.colorbar(m, ax=ax, shrink=0.8)
        outline(ax)
    wmid = end["w"].detach().cpu().numpy()[k_mid]
    lim = np.percentile(abs(wmid), 99.9)
    m = axs[2].pcolormesh(lon2, lat2, wmid, vmin=-lim, vmax=lim, cmap="RdBu_r", shading="auto")
    axs[2].set_title(f"vertical velocity level {k_mid} after {a.steps} steps from the WeatherNext 2 start (m/s)",
                     fontsize=9)
    fig.colorbar(m, ax=axs[2], shrink=0.8)
    fig.savefig(out / "3-window-end.png", dpi=110)
    plt.close(fig)

    rec["maps"] = ["1-start.png", "2-gradient-on-frame.png", "3-window-end.png"]
    rec["levels_plotted"] = {"low": k_low, "mid": k_mid}
    rec["gpu"] = torch.cuda.get_device_name(dev)
    (out / "receipt.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: rec[k] for k in ("checks", "map_dot_real_shape", "window", "gradient_check", "memory")},
                     default=str, indent=1))


if __name__ == "__main__":
    main()

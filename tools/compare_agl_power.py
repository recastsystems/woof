"""Compare paired single-time WRF histories on the same horizontal grid.

Always derive one bulk reflectivity from the mass fields on both grids. Report
the native radar product separately when both histories carry it. Use the same
times, plane removal, Hann window and Fourier bins for each comparison.

Example
    python tools/compare_agl_power.py reference/ forecast/ \
        --start 2023-03-31T21:20 --count 6 --step-minutes 5 > power.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

import netCDF4
import numpy as np


def at_height(field, heights, target, *, nearest=False):
    """Interpolate at the local mass-level heights, rejecting extrapolation."""
    if (heights.shape != field.shape or not np.isfinite(heights).all()
            or not np.all(np.diff(heights, axis=0) > 0)
            or heights[0].max() > target or heights[-1].min() < target):
        raise ValueError("Every column must bracket the target in increasing height order")
    upper = np.argmax(heights >= target, axis=0).clip(min=1)
    j, i = np.indices(upper.shape)
    lo, hi = (upper - 1, j, i), (upper, j, i)
    w = (target - heights[lo]) / (heights[hi] - heights[lo])
    if nearest:
        return np.where(w <= .5, field[lo], field[hi])
    return (1 - w) * field[lo] + w * field[hi]


def radar_fields(read, height, target):
    """Fixed-intercept Rayleigh estimate, extending the rain law in core/refl.py."""
    p = read("P") + read("PB")
    temp = (read("T") + 300) * (p / 1e5) ** (2 / 7)
    vapor = read("QVAPOR").clip(min=0)
    rho = p * (1 + vapor) / (287 * temp * (1 + vapor / .622))

    def moment(q, density, intercept):
        return 720e18 * (rho * q.clip(min=0) / (np.pi * density)) ** 1.75 * intercept ** -.75

    def dbz(z):
        return 10 * np.log10(z.clip(min=.001))

    qr = read("QRAIN")
    rain = moment(qr, 1000, 8e6)
    snow = moment(read("QSNOW"), 100, 2e7) * .224 * .1**2
    graupel = moment(read("QGRAUP"), 400, 4e6) * .224 * .4**2
    bulk = dbz(rain + snow + graupel)
    # The floor belongs after interpolation in dBZ, even for mixed wet/dry columns.
    return {
        "bulk_dbz": at_height(bulk, height, target).clip(min=0),
        "nearest_dbz": at_height(bulk, height, target, nearest=True).clip(min=0),
        "rain_dbz": at_height(dbz(rain), height, target).clip(min=0),
        "rain_kg_kg": at_height(qr, height, target),
    }


def field(variable, index):
    value = np.ma.asarray(variable[index], dtype=np.float64)
    if np.ma.is_masked(value) or not np.isfinite(value).all():
        raise ValueError(f"Missing or non-finite {variable.name}")
    return np.asarray(value)


def sample(path, when, target, trim):
    with netCDF4.Dataset(path) as ds:
        stamp = ds["Times"][0].tobytes().decode().replace("_", "T", 1)
        if (len(ds.dimensions["Time"]) != 1
                or datetime.fromisoformat(stamp.replace("_", ":")) != when):
            raise ValueError(f"Expected a single record at {when} in {path}")
        if ds.DX != ds.DY or ds.DX <= 0:
            raise ValueError("Need square cells with positive spacing")
        yx = (slice(trim, -trim or None),) * 2
        coords = np.stack([field(ds[k], (0, *yx)) for k in ("XLAT", "XLONG")])
        if min(coords.shape[1:]) < 32:
            raise ValueError("Need at least 32 cells across the interior")
        faces = field(ds["PH"], (0, slice(None), *yx))
        faces += field(ds["PHB"], (0, slice(None), *yx))
        h = (faces[1:] + faces[:-1]) / (2 * 9.80665) - field(ds["HGT"], (0, *yx))
        # Read only the slab enclosing all column brackets.
        top = np.argmax(h >= target, axis=0)
        slab = slice(max(0, int(top.min()) - 1), max(2, int(top.max()) + 1))
        if (h[-1] < target).any() or (np.diff(h, axis=0) <= 0).any():
            raise ValueError(f"Invalid height range in {path}")

        def read(key):
            return field(ds[key], (0, slab, *yx))

        values = radar_fields(read, h[slab], target)
        if "REFL_10CM" in ds.variables:
            values["native_dbz"] = at_height(read("REFL_10CM"), h[slab], target).clip(min=0)
        return float(ds.DX), coords, values


def spectrum(a):
    """Return radial ring means and Parseval variance over the 2–4 cell band."""
    ny, nx = a.shape
    x = np.arange(nx) - (nx - 1) / 2
    y = np.arange(ny) - (ny - 1) / 2
    flat = (a - a.mean() - (a.mean(0) @ x) * x / (x @ x)
            - (a.mean(1) @ y) * y[:, None] / (y @ y))
    taper = np.outer(np.hanning(ny), np.hanning(nx))
    power = np.abs(np.fft.fft2(flat * taper))**2 / np.sum(taper**2)
    n = min(nx, ny)
    radius = np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.fftfreq(nx))
    k = np.rint(n * radius).astype(int).ravel()
    counts = np.bincount(k)
    summed = np.bincount(k, power.ravel())
    keep = np.arange(1, n // 2 + 1)
    band = keep[keep >= n / 4]
    return summed[keep] / counts[keep], float(summed[band].sum() / a.size)


def ratio(a, b):
    return float(a / b) if b else None


def summarize(pairs):
    """Average ring powers over time before taking ratios."""
    n = min(pairs[0][0].shape)
    wave = n / np.arange(1, n // 2 + 1)
    bins = [int(np.argmin(abs(wave - size))) for size in (2, 3, 4)]
    result = {"wavelength_cells": wave[bins].tolist()}
    for i, label in enumerate(("reference", "forecast")):
        spectra, band = zip(*(spectrum(pair[i]) for pair in pairs))
        power = np.mean(spectra, axis=0)
        result[label] = {
            "mean_power": power[bins].tolist(),
            "long_wave_sum": float(power[wave >= 16].sum()),
            "band_rms": float(np.sqrt(np.mean(band))),
            "band_variance_by_time": list(band),
        }
    a, b = result["forecast"], result["reference"]
    scale = ratio(a["long_wave_sum"], b["long_wave_sum"])
    result["long_wave_ratio"] = scale
    raw = [ratio(u, v) for u, v in zip(a["mean_power"], b["mean_power"])]
    result["raw"] = raw
    result["normalized"] = [ratio(r, scale) if r is not None else None for r in raw]
    return result


def compare(reference, forecast, times, domain, target, trim):
    collected = {}
    grid = None
    for when in times:
        stem = f"wrfout_d{domain:02d}_{when:%Y-%m-%d_%H_%M_%S}"
        pair = []
        for root in (reference, forecast):
            path = root / stem
            if not path.is_file():
                path = root / stem.replace(":", "_")
            spacing, coords, values = sample(path, when, target, trim)
            if grid is None:
                grid = spacing, coords
            if (spacing != grid[0] or coords.shape != grid[1].shape
                    or not np.allclose(coords, grid[1], rtol=0, atol=5e-5)):
                raise ValueError(f"Grid mismatch at {path}")
            pair.append(values)
        for key in pair[0].keys() & pair[1].keys():
            collected.setdefault(key, []).append((pair[0][key], pair[1][key]))
    return {
        "times": [t.isoformat() for t in times],
        "trim_cells": trim,
        "height_agl_m": target,
        "spacing_m": grid[0],
        "interior_shape": list(grid[1].shape[1:]),
        "fields": {key: summarize(rows) for key, rows in sorted(collected.items())
                   if len(rows) == len(times)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("--start", required=True, type=datetime.fromisoformat,
                        help="First valid UTC time, e.g. 2023-03-31T21:20")
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--step-minutes", type=int, default=5)
    parser.add_argument("--domain", type=int, default=2)
    parser.add_argument("--height", type=float, default=1000)
    parser.add_argument("--trim", type=int, default=30)
    args = parser.parse_args()
    if args.start.tzinfo or args.start.microsecond:
        parser.error("Use UTC at whole seconds without a zone suffix")
    if min(args.count, args.step_minutes, args.domain) < 1 or args.trim < 0:
        parser.error("Counts and domain must be positive, trim must be nonnegative")
    times = [args.start + timedelta(minutes=i * args.step_minutes) for i in range(args.count)]
    result = compare(args.reference, args.forecast, times, args.domain, args.height, args.trim)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

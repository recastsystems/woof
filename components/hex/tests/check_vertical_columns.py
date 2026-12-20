"""Check the native FCT update against each internal vertical face.

Keep the real mass and moisture, with prescribed updrafts and downdrafts
that vanish at both lids. Disable the horizontal stencil so every column
has a known integral and the extrema come from the adjacent levels.
"""

import argparse
import json
import tempfile

import netCDF4
import numpy as np
from check_fct_columns import WATER, compile_host


def check(d, dt, launch, omit):
    def load(key):
        return np.ascontiguousarray(d[key][:].squeeze())

    area = load("areaCell").astype("d")
    w = area / area.sum()
    zz = load("zz").astype("f")
    dz = (np.diff(load("zgrid").astype("d"), axis=1) * zz).mean(axis=0)
    inv = (1 / dz).astype("f")
    rho = np.ascontiguousarray((load("rho") / zz).T, "f")
    levels, n = rho.shape
    assert dt > 0 and levels == len(dz) and n == len(w)
    # Carry no more than 1/8 of the smaller layer mass through each face.
    # Use both signs, and a nonzero flux at the two one-sided stencils.
    before = dz[:, None] * rho
    velocity = np.zeros((levels + 1, n), "f")
    sign = np.where(np.arange(1, levels) % 4 < 2, 1.0, -1.0)[:, None]
    velocity[1:-1] = sign * np.minimum(before[1:], before[:-1]) / (8.0 * dt)
    fzm = np.zeros(levels + 1, "f")
    fzm[1:-1] = dz[:-1] / (dz[:-1] + dz[1:])
    fn = 1 - fzm
    count = np.zeros(n, "i")
    empty_i = np.zeros(1, "i")
    empty = np.zeros(1, "f")
    ia = (1 / area).astype("f")
    target = np.empty_like(rho)
    launch(
        "transport_target_density_v841",
        levels,
        n,
        0,
        0,
        1,
        dt,
        count,
        empty_i,
        empty,
        empty,
        ia,
        empty,
        velocity,
        inv,
        rho,
        rho,
        target,
    )
    assert np.isfinite(target).all() and target.min() > 0
    after = dz[:, None] * target
    faces = dt * velocity.astype("d")
    rejected = 0

    def assess(key, old, new, amount, donor=None, correction=None, low_mass=None):
        nonlocal rejected
        assert not amount[[0, -1]].any()
        delta = new - old
        incoming = amount[:-1]
        outgoing = amount[1:]
        net = incoming - outgoing
        if omit:
            net = -outgoing
        residual = delta - net
        screen = 2.0**-23 * (abs(old) + abs(new) + abs(incoming) + abs(outgoing))
        # Per-layer absolute errors are summed before cancellation.
        summed = residual @ w
        error = abs(residual) @ w
        limit = screen @ w
        assert np.isfinite(error).all() and np.isfinite(limit).all()
        above = int((error > limit).sum())
        rejected += above
        native = {}
        if donor is not None:
            used = donor.astype("d") + correction
            actual = delta - (used[:-1] - used[1:])
            local = abs(actual) @ w
            # Replay just the last multiply/subtract pair. Splitting
            # before max(0,q) distinguishes clipping from conversion.
            pre = low_mass - inv[:, None] * (correction[1:] - correction[:-1])
            predicted = after * np.maximum(pre / target, 0)
            np.testing.assert_array_equal(predicted, new)
            width = dz[:, None]
            parts = {}

            def record(name, term):
                parts[name] = {
                    "signed": (term @ w).tolist(),
                    "absolute": (abs(term) @ w).tolist(),
                }

            record(
                "low_order",
                width * low_mass - old - (donor[:-1].astype("d") - donor[1:]),
            )
            record(
                "correction",
                width * (pre.astype("d") - low_mass)
                - (correction[:-1].astype("d") - correction[1:]),
            )
            record("clip", width * np.maximum(-pre, 0))
            record("conversion", new - width * np.maximum(pre, 0))
            native = {
                "different_donor_words": 0,
                "parts": parts,
                "native_absolute": local.tolist(),
                "native_residual": (actual @ w).tolist(),
                "native_flags": int((local > limit).sum()),
                "donor_abs": (abs(donor.astype("d")) @ w).tolist(),
                "correction_abs": (abs(correction.astype("d")) @ w).tolist(),
                "donor_error": (abs(amount - used) @ w).tolist(),
            }
        print(
            json.dumps(
                dict(
                    n=n,
                    levels=levels,
                    dt=dt,
                    field=key,
                    omitted=omit,
                    **native,
                    change=(delta @ w).tolist(),
                    flux=(amount @ w).tolist(),
                    source=(net @ w).tolist(),
                    absolute=error.tolist(),
                    residual=summed.tolist(),
                    screen=limit.tolist(),
                    flags=above,
                    total=float(summed.sum()),
                    water_W_m2=None
                    if key == "dry"
                    else float(summed.sum() * 2.5e6 / dt),
                ),
                allow_nan=False,
            ),
            flush=True,
        )

    assess("dry", before, after, faces)
    for key in WATER:
        if key not in d.variables:
            continue
        q = np.ascontiguousarray(load(key).T, "f")
        old, source, low, high, mass, inc, out, result = [
            np.empty_like(q) for _ in range(8)
        ]
        source.fill(0.0)
        hi, res = np.empty_like(velocity), np.empty_like(velocity)
        launch("transport_vertical_flux", 1, levels, n, 0.25, q, velocity, fzm, fn, hi)
        launch(
            "fct_minmax_source",
            1,
            levels,
            n,
            0,
            dt,
            count,
            empty_i,
            q,
            source,
            rho,
            old,
            low,
            high,
        )
        lost, gained = np.zeros_like(velocity), np.zeros_like(velocity)
        launch(
            "fct_vertical_low_order_v841",
            1,
            levels,
            n,
            dt,
            old,
            rho,
            velocity,
            inv,
            hi,
            mass,
            res,
            inc,
            out,
            lost,
            gained,
        )
        np.testing.assert_array_equal(lost.view("u4"), gained.view("u4"))
        launch("fct_scale", 1, levels, n, low, high, target, mass, inc, out)
        launch("fct_limit_vertical", 1, levels, n, inc, out, res)
        launch(
            "fct_finish_v841",
            1,
            levels,
            n,
            0,
            0,
            count,
            empty_i,
            empty,
            ia,
            inv,
            empty,
            res,
            target,
            mass,
            result,
        )
        assert np.isfinite(result).all() and result.min() >= 0.0
        # Reconstruct the donor contribution independently in double
        # precision. res already contains the step duration.
        flux = res.astype("d")
        flux[1:-1] += faces[1:-1] * np.where(velocity[1:-1] > 0, q[:-1], q[1:])
        assess(key, before * q, after * result, flux, lost, res, mass)
    assert rejected == 0, f"{rejected} layer budgets above screen"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--dt", required=True, type=float)
    p.add_argument("--omit-incoming", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as t, netCDF4.Dataset(a.input) as d:
        d.set_auto_mask(False)
        check(d, a.dt, compile_host(t, capture_vertical=True), a.omit_incoming)

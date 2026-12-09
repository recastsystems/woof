"""Compare a gradient with a pair of locally consistent centered forecast differences."""
import argparse
import json
import math
from pathlib import Path


def check(base, pairs, kind, gradient=None, repeat_difference=0.0):
    """Choose amplitudes using only the signed forecasts on a single fixed support."""
    if kind not in ("station", "coefficient"):
        raise ValueError("kind must be station or coefficient")
    if not math.isfinite(base) or not math.isfinite(repeat_difference) or repeat_difference < 0:
        raise ValueError("invalid control loss or repeat difference")
    if gradient is not None and not math.isfinite(gradient):
        raise ValueError("non-finite gradient")
    coefficient = kind == "coefficient"
    seen = set()
    slopes = []
    floor = 8 * max(repeat_difference, math.ulp(base))
    for pair in sorted(pairs, key=lambda p: p["h"], reverse=coefficient):
        h, plus, minus = (float(pair[k]) for k in ("h", "plus", "minus"))
        if h <= 0 or h in seen or not all(map(math.isfinite, (h, plus, minus))):
            raise ValueError("each centered pair needs a distinct positive h and two finite losses")
        seen.add(h)
        left, right = (base - minus) / h, (plus - base) / h
        center = (plus - minus) / (2 * h)
        balanced = center != 0 and max(abs(right - center), abs(left - center)) <= 0.1 * abs(center)
        above_noise = min(abs(plus - base), abs(minus - base)) > floor
        slopes.append(dict(h=h, center=center, left=left, right=right,
                           balanced=balanced, above_noise=above_noise))
    report = dict(
        kind=kind, slopes=slopes, selected=None, sign_pass=None, size_pass=None,
        pair_drift_limit=0.03 if coefficient else 0.10,
        require_balanced_sides=coefficient, loss_resolution_floor=floor,
    )
    for a, b in zip(slopes, slopes[1:]):
        x, y = a["center"], b["center"]
        drift = 0.03 if coefficient else 0.10
        if x * y <= 0 or abs(x - y) > drift * max(abs(x), abs(y)):
            continue
        if coefficient and not all(s["balanced"] and s["above_noise"] for s in (a, b)):
            continue
        report["selected"] = [a["h"], b["h"]]
        report["reference"] = y if coefficient else (x + y) / 2
        if gradient is not None:
            errors = [abs(gradient - fd) / abs(fd) for fd in (x, y)]
            report["sign_pass"] = gradient * y > 0
            report["relative_errors"] = errors
            ratio = errors[-1] if coefficient else max(errors)
            report["size_pass"] = ratio <= 0.10
            report["within_one_percent"] = ratio <= 0.01
        break
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, help="JSON with base, pairs [{h, plus, minus}], optional repeat_difference")
    parser.add_argument("--kind", choices=("station", "coefficient"), required=True)
    parser.add_argument("--gradient", type=float)
    args = parser.parse_args()
    data = json.loads(args.receipt.read_text())
    print(json.dumps(check(data["base"], data["pairs"], args.kind, args.gradient,
                           data.get("repeat_difference", 0.0)), indent=2, allow_nan=False))

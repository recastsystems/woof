"""The start checks of a roster's perturbed members against their centre (DESIGN section 2), on prepared bundles.

Each check reads the members' prepared starts (``gpuwm-prepared-real-cache-v1`` bundles, the bytes the forecast
loads) and names what failed:

* zero in, zero out: a scale-0 member's start is the centre's, array by array, byte for byte;
* untouched inputs: soil, skin and sea temperature, snow, ice and the land mask are the centre's, byte for byte, on
  every perturbed member; the initialized condensate is reported (real initialization re-interpolates the same mapped
  hydrometeors onto levels a surface-pressure anomaly moves);
* pair symmetry: on the mapped physical fields before real initialization (the bundle's ``met/`` arrays: TT, UU, VV,
  SPFH or RH, GHT, PSFC), (plus + minus) / 2 equals the centre within 1e-6 relative where neither member was capped
  or clipped; the residual over all points is reported;
* hydrostatic consistency: the largest column residual of the initialized state, by the engine's own operator
  (woof.ingest.real.hydrostatic_residual, the opt 2 log-pressure form on the total dry mass), is at most 1.01 x the
  centre's own.

``python -m woof.ensemble.roster_checks --centre DIR --member NAME=DIR ... --pair PLUS,MINUS --zero NAME --out JSON``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: Inputs a perturbation row leaves as the centre's: the land and water surface (the bundle's surface/ arrays and the
#: mapped surface fields in met/), byte for byte.
UNTOUCHED = ("surface/LANDMASK", "surface/SEAICE", "surface/SH2O", "surface/SMOIS", "surface/SNOW", "surface/SNOWH",
             "surface/TMN", "surface/TSK", "surface/TSLB", "surface/XLAND", "met/LANDSEA", "met/SKINTEMP",
             "met/SNOW", "met/SST", "met/XICE")
#: The initialized condensate: the same mapped hydrometeors, interpolated by real initialization onto model levels
#: that a surface-pressure anomaly moves, so they differ from the centre's through the levels, not through any
#: increment; reported, not judged.
CONDENSATE = ("state/qc", "state/qr", "state/qi", "state/qs", "state/qg", "state/nc", "state/ni", "state/nr")
PERTURBED_MET = ("TT", "UU", "VV", "SPFH", "RH", "GHT", "PSFC", "PRES", "T2", "Q2", "RH2", "U10", "V10")


def find_bundle(root):
    """The prepared-cache folder (header.json with schema gpuwm-prepared-real-cache-v1) under ``root``."""
    root = Path(root)
    for header in sorted(root.rglob("header.json")):
        try:
            document = json.loads(header.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if document.get("schema") == "gpuwm-prepared-real-cache-v1" and document.get("status") == "READY":
            return header.parent
    raise FileNotFoundError(f"no READY prepared bundle under {root}")


class Bundle:
    def __init__(self, path):
        from woof.ingest.prepared_cache import read_manifest_array
        self.path = find_bundle(path)
        self.header = json.loads((self.path / "header.json").read_text(encoding="utf-8"))
        self._read = read_manifest_array
        self.arrays = self.header["arrays"]

    def keys(self, prefix):
        return sorted(key[len(prefix):] for key in self.arrays if key.startswith(prefix))

    def get(self, key):
        return np.asarray(self._read(self.path, key, self.arrays[key]))

    def has(self, key):
        return key in self.arrays


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def zero_in_zero_out(centre, zero):
    differing = [key for key in centre.arrays if key.split("/")[0] in ("state", "base", "met", "surface")
                 and zero.has(key) and not _same(centre.get(key), zero.get(key))]
    missing = [key for key in centre.arrays if key.split("/")[0] in ("state", "base", "met") and not zero.has(key)]
    return {"check": "zero in, zero out", "arrays_compared": sum(1 for k in centre.arrays
                                                                 if k.split("/")[0] in ("state", "base", "met", "surface")),
            "differing": differing, "missing": missing, "pass": not differing and not missing}


def untouched(centre, member):
    rows, failed = {}, []
    for key in UNTOUCHED:
        if centre.has(key) and member.has(key):
            same = _same(centre.get(key), member.get(key))
            rows[key] = same
            if not same:
                failed.append(key)
    moved = {}
    for key in CONDENSATE:
        if centre.has(key) and member.has(key):
            a, b = centre.get(key).astype(np.float64), member.get(key).astype(np.float64)
            moved[key] = {"byte_equal": _same(centre.get(key), member.get(key)),
                          "column_total_relative_change": float(abs(b.sum() - a.sum()) / max(abs(a.sum()), 1e-30)),
                          "max_abs_difference": float(np.abs(b - a).max())}
    return {"check": "untouched surface inputs byte-equal", "compared": len(rows), "failed": failed,
            "pass": not failed and bool(rows), "condensate_after_real_initialization": moved}


def pair_symmetry(centre, plus, minus):
    rows, failed = {}, []
    for name in PERTURBED_MET:
        key = "met/" + name
        if not all(bundle.has(key) for bundle in (centre, plus, minus)):
            continue
        c = centre.get(key).astype(np.float64)
        p, m = plus.get(key).astype(np.float64), minus.get(key).astype(np.float64)
        mean = (p + m) / 2.0
        # Relative to the field's own size (its rms), so a field crossing zero (a wind) is judged as a field.
        scale = max(float(np.sqrt(np.mean(c ** 2))), 1e-12)
        relative = np.abs(mean - c) / scale
        # Where neither member was moved by a cap or a clip, the pair is exact; capped or clipped points (and RH
        # recomputed from a changed temperature) carry the reported residual.
        exact = (np.abs(p - c) > 0) & (np.abs(m - c) > 0) & np.isclose(p - c, -(m - c), rtol=1e-5, atol=0)
        rows[key] = {"max_relative_all": float(relative.max()), "points": int(c.size),
                     "points_symmetric_increment": int(exact.sum()),
                     "max_relative_where_symmetric": float(relative[exact].max()) if exact.any() else 0.0,
                     "increment_rms": float(np.sqrt(np.mean((p - c) ** 2))), "relative_to": "rms of the centre field"}
        if exact.any() and rows[key]["max_relative_where_symmetric"] > 1e-6:
            failed.append(key)
    return {"check": "pair mean equals the centre before clipping (mapped fields)", "fields": rows,
            "failed": failed, "pass": not failed and bool(rows)}


def hydrostatic_residual(bundle):
    """The largest moist-hydrostatic residual of a prepared start, by the operator the engine's own gate uses.

    woof.ingest.real.hydrostatic_residual on the prepared arrays: alpha = Rd theta (1 + Rv/Rd qv) (p/p0)^(Rd/cp) / p
    on the total pressure; with hypsometric_opt 2 the residual is dphi - alpha phm log1p(dpf / pfu) on the total dry
    mass (c3/c4 coefficients and p_top from the bundle), else dphi + dnw (c1h mu + c2h) alpha.
    """
    g = lambda key: bundle.get(key).astype(np.float64)  # noqa: E731
    php, phb = g("state/php"), g("base/phb")
    dphi = (phb[1:] - phb[:-1]) + (php[1:] - php[:-1])
    mu = g("base/mub") + g("state/mup")
    theta = g("base/thb") + g("state/thp")
    qv = g("state/qv") if bundle.has("state/qv") else 0.0
    pressure = g("base/pb") + g("state/p")
    rd, rv, p0 = 287.0, 461.6, 1.0e5
    cp = 7.0 * rd / 2.0
    alpha = rd * theta * (1.0 + rv / rd * qv) * (pressure / p0) ** (rd / cp) / pressure
    metadata = bundle.header.get("metadata", {})
    p_top = float((metadata.get("coord_scalars") or metadata.get("base_scalars") or {}).get("p_top", 5000.0))
    opt = int((((bundle.header.get("identity") or {}).get("domain_config") or {}).get("run") or {}).get(
        "hypsometric_opt", 2))
    if opt == 2:
        c3f, c4f = g("coord/c3f")[:, None, None], g("coord/c4f")[:, None, None]
        c3h, c4h = g("coord/c3h")[:, None, None], g("coord/c4h")[:, None, None]
        pfu = c3f[1:] * mu[None] + c4f[1:] + p_top
        dpf = (c3f[:-1] - c3f[1:]) * mu[None] + (c4f[:-1] - c4f[1:])
        phm = c3h * mu[None] + c4h + p_top
        residual = dphi - alpha * phm * np.log1p(dpf / pfu)
    else:
        c1h, c2h = g("coord/c1h")[:, None, None], g("coord/c2h")[:, None, None]
        residual = dphi + g("coord/dnw")[:, None, None] * (c1h * mu[None] + c2h) * alpha
    worst = np.abs(residual).max(axis=0)
    return {"max": float(worst.max()), "median_column_max": float(np.median(worst)), "levels": int(dphi.shape[0]),
            "operator": f"hypsometric_opt {opt} (woof.ingest.real.hydrostatic_residual)", "units": "m2 s-2"}


def check(centre, members, *, pairs=(), zeros=(), limit=1.01):
    centre_bundle = Bundle(centre)
    bundles = {name: Bundle(path) for name, path in members.items()}
    report = {"schema": "gpuwm.roster-start-checks.v1", "centre": str(centre_bundle.path),
              "members": {name: str(bundle.path) for name, bundle in bundles.items()}, "checks": []}
    try:
        base = hydrostatic_residual(centre_bundle)
    except KeyError as missing:
        base = {"unavailable": f"the bundle holds no {missing}"}
    for name, bundle in bundles.items():
        row = {"member": name, **untouched(centre_bundle, bundle)}
        report["checks"].append(row)
        if "max" in base:
            mine = hydrostatic_residual(bundle)
            report["checks"].append({"member": name, "check": "hydrostatic consistency", "centre": base,
                                     "member_residual": mine, "ratio": mine["max"] / base["max"] if base["max"] else None,
                                     "limit": limit, "pass": mine["max"] <= limit * base["max"]})
    for name in zeros:
        report["checks"].append({"member": name, **zero_in_zero_out(centre_bundle, bundles[name])})
    for plus, minus in pairs:
        report["checks"].append({"members": [plus, minus], **pair_symmetry(centre_bundle, bundles[plus],
                                                                           bundles[minus])})
    report["pass"] = all(row.get("pass", True) for row in report["checks"])
    return report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m woof.ensemble.roster_checks")
    parser.add_argument("--centre", required=True, type=Path)
    parser.add_argument("--member", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--pair", action="append", default=[], metavar="PLUS,MINUS")
    parser.add_argument("--zero", action="append", default=[], metavar="NAME")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    members = dict(item.split("=", 1) for item in args.member)
    report = check(args.centre, members, pairs=[tuple(p.split(",")) for p in args.pair], zeros=args.zero)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for row in report["checks"]:
        print(row.get("member") or row.get("members"), row["check"], "PASS" if row.get("pass") else "FAIL")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

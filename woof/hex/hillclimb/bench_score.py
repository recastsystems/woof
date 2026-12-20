# SPDX-License-Identifier: Apache-2.0
"""The hillclimb scorer (``hex-hillclimb-scorer/1``): per-case statistics, their aggregate over cases, the bootstrap
over cases and the composite, all by the fixed rules of ``data/hillclimb/scorer.v1.json``.

A case contributes sufficient statistics (mean squared error, mean error, anomaly correlation, rain contingency
counts); every posted number is an aggregate of those over the scored cases, each case weighted equally (rain counts
are summed). The bootstrap redraws whole cases with a fixed seed, so the same per-case statistics always give the
same ranges.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from . import bench_fields as bf
from .bench_truth import obs_from_pack, rain_days

TRUTHS = {"gfs-analysis": "anl", "era5": "era5"}
WIND_LEVELS = (850, 250)


def _region_masks(lat: np.ndarray, scorer: dict) -> dict[str, np.ndarray]:
    return {name: (lat >= lo) & (lat <= hi) for name, (lo, hi) in scorer["regions"].items()}


def _wmean(w: np.ndarray, x: np.ndarray) -> float:
    s = float(w.sum())
    return float((w * x).sum() / s) if s > 0 else float("nan")


def _acc(w: np.ndarray, af: np.ndarray, ao: np.ndarray) -> float:
    s = float(w.sum())
    if s <= 0:
        return float("nan")
    af = af - (w * af).sum() / s
    ao = ao - (w * ao).sum() / s
    den = math.sqrt(float((w * af * af).sum()) * float((w * ao * ao).sum()))
    return float((w * af * ao).sum() / den) if den > 0 else float("nan")


def case_stats(reduced: dict[str, np.ndarray], truth: dict[str, np.ndarray], scorer: dict, table: dict,
               case: dict) -> dict[str, float]:
    """Every per-case statistic the scorer aggregates, by name."""

    out: dict[str, float] = {}
    lat15 = np.repeat(bf.LAT15[:, None], 240, axis=1)
    cos15 = np.clip(np.cos(np.deg2rad(lat15)), 0.0, None)
    regions = _region_masks(lat15, scorer)
    masks = {"t850": truth["mask_t850"].astype(bool), "mslp": truth["mask_mslp"].astype(bool)}
    leads = [int(x) for x in table["leads_h"]]
    for tname, prefix in TRUTHS.items():
        sums: dict[tuple, list[float]] = {}
        for lead in leads:
            for var in ("z500", "t850", "t500", "mslp", "t2m"):
                fk, ok = f"fc_{lead}_{var}", f"{prefix}_{lead}_{var}"
                if fk not in reduced or ok not in truth:
                    continue
                f, o = reduced[fk], truth[ok]
                good = np.isfinite(f) & np.isfinite(o) & masks.get(var, np.ones_like(f, bool))
                err = np.where(good, f - o, 0.0)
                ck = f"clim_{lead}_{var}"
                for rname, rmask in regions.items():
                    w = cos15 * (good & rmask)
                    mse = _wmean(w, err * err)
                    out[f"f|{tname}|{var}|{rname}|{lead}|mse"] = mse
                    out[f"f|{tname}|{var}|{rname}|{lead}|bias"] = _wmean(w, err)
                    sums.setdefault((var, rname), []).append(mse)
                    if ck in truth:
                        c = truth[ck]
                        out[f"f|{tname}|{var}|{rname}|{lead}|acc"] = _acc(w, np.where(good, f - c, 0.0),
                                                                           np.where(good, o - c, 0.0))
            for lev in WIND_LEVELS:
                keys = [f"fc_{lead}_u{lev}", f"fc_{lead}_v{lev}", f"{prefix}_{lead}_u{lev}", f"{prefix}_{lead}_v{lev}"]
                if not all(k in reduced for k in keys[:2]) or not all(k in truth for k in keys[2:]):
                    continue
                du = reduced[keys[0]] - truth[keys[2]]
                dv = reduced[keys[1]] - truth[keys[3]]
                good = np.isfinite(du) & np.isfinite(dv)
                e2 = np.where(good, du * du + dv * dv, 0.0)
                for rname, rmask in regions.items():
                    mse = _wmean(cos15 * (good & rmask), e2)
                    out[f"f|{tname}|wind{lev}|{rname}|{lead}|mse"] = mse
                    sums.setdefault((f"wind{lev}", rname), []).append(mse)
        for (var, rname), vals in sums.items():
            if len(vals) == len(leads):
                out[f"f|{tname}|{var}|{rname}|all|mse"] = float(np.mean(vals))
    # observations: the withheld stations
    obs_all: dict[tuple, list[float]] = {}
    for lead in leads:
        obs = obs_from_pack(truth, lead)
        for fam, rec in obs.items():
            eq = {k[len(f"eq_{lead}_{fam}_"):]: reduced[k] for k in reduced if k.startswith(f"eq_{lead}_{fam}_")}
            if not eq:
                continue
            lat = rec["lat"]
            et = eq["t"] - rec["t"]
            ew2 = (eq["u"] - rec["u"]) ** 2 + (eq["v"] - rec["v"]) ** 2
            # the scorer's gross check against the GFS analysis (truth packs carry the marks)
            if "qct" in rec:
                et = np.where(rec["qct"].astype(bool), et, np.nan)
            if "qcw" in rec:
                ew2 = np.where(rec["qcw"].astype(bool), ew2, np.nan)
            for rname, (lo, hi) in scorer["regions"].items():
                rm = (lat >= lo) & (lat <= hi)
                for var, e, sq in (("t", et, et * et), ("wind", None, ew2)):
                    g = rm & np.isfinite(sq)
                    n = int(g.sum())
                    out[f"o|{fam}|{var}|{rname}|{lead}|n"] = float(n)
                    if n:
                        out[f"o|{fam}|{var}|{rname}|{lead}|mse"] = float(sq[g].mean())
                        if e is not None:
                            out[f"o|{fam}|{var}|{rname}|{lead}|bias"] = float(e[g].mean())
                        acc = obs_all.setdefault((fam, var, rname), [0.0, 0.0, 0])
                        acc[0] += float(sq[g].sum())
                        acc[1] += float(e[g].sum()) if e is not None else 0.0
                        acc[2] += n
    for (fam, var, rname), (sse, se, n) in obs_all.items():
        out[f"o|{fam}|{var}|{rname}|all|mse"] = sse / n
        out[f"o|{fam}|{var}|{rname}|all|n"] = float(n)
        if var == "t":
            out[f"o|{fam}|{var}|{rname}|all|bias"] = se / n
    # rain against GPCP: area-weighted contingency counts
    lat10 = np.repeat(bf.LAT10[:, None], 360, axis=1)
    lo, hi = -60.0, 60.0
    wr = np.cos(np.deg2rad(lat10)) * ((lat10 >= lo) & (lat10 <= hi))
    thr = scorer["rain"]["thresholds_mm_per_day"]
    for s, e in rain_days(case, int(table["hours"])):
        fk, ok = f"rain_{s}_{e}", f"gpcp_{s}_{e}"
        if fk not in reduced or ok not in truth:
            continue
        f, o = reduced[fk], truth[ok]
        good = np.isfinite(f) & np.isfinite(o)
        w = wr * good
        for t in thr:
            fy, oy = f >= t, o >= t
            cells = {"a": fy & oy, "b": fy & ~oy, "c": ~fy & oy, "d": ~fy & ~oy}
            for k, m in cells.items():
                v = float((w * m).sum())
                out[f"r|{s}_{e}|{t:g}|{k}"] = v
                out[f"r|all|{t:g}|{k}"] = out.get(f"r|all|{t:g}|{k}", 0.0) + v
    return out


# --------------------------------------------------------------------------------------------------------- aggregate

def _kind(key: str) -> str:
    return key.rsplit("|", 1)[-1]


def aggregate(stats_by_case: dict[str, dict[str, float]], weights: np.ndarray | None = None
              ) -> tuple[list[str], np.ndarray]:
    """Aggregate per-case statistics; ``weights`` is (draws, cases) of case counts, None for the plain aggregate.

    Returns (keys, values[draws or 1, keys]): mean over present cases for mse/bias/acc, sums for counts."""

    cases = sorted(stats_by_case)
    keys = sorted({k for s in stats_by_case.values() for k in s})
    S = np.full((len(cases), len(keys)), np.nan)
    col = {k: i for i, k in enumerate(keys)}
    for r, c in enumerate(cases):
        for k, v in stats_by_case[c].items():
            S[r, col[k]] = v
    W = np.ones((1, len(cases))) if weights is None else np.asarray(weights, float)
    present = np.isfinite(S)
    Sz = np.where(present, S, 0.0)
    total = W @ Sz
    counted = W @ present.astype(float)
    kinds = np.array([_kind(k) for k in keys])
    is_sum = np.isin(kinds, ["a", "b", "c", "d", "n"])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counted > 0, total / np.where(counted > 0, counted, 1.0), np.nan)
    vals = np.where(is_sum[None, :], total, mean)
    return keys, vals


def _ets(a, b, c, d):
    n = a + b + c + d
    with np.errstate(invalid="ignore", divide="ignore"):
        ar = (a + b) * (a + c) / n
        return (a - ar) / (a + b + c - ar)


def derive(keys: list[str], vals: np.ndarray, scorer: dict) -> dict[str, Any]:
    """Terms and components from aggregated statistics (vals[draws, keys])."""

    idx = {k: i for i, k in enumerate(keys)}

    def g(k):
        return vals[:, idx[k]] if k in idx else np.full(vals.shape[0], np.nan)

    terms: dict[str, dict[str, np.ndarray]] = {}
    for name, t in scorer["terms"].items():
        if t["metric"] == "acc":
            lead = t["lead_h"][0]
            parts = [g(f"f|{t['truth']}|{t['var']}|{r}|{lead}|acc") for r in t["regions"]]
            terms[name] = {"value": np.mean(parts, axis=0)}
        elif t["metric"] == "rmse" and "family" in t:
            terms[name] = {v: np.sqrt(g(f"o|{t['family']}|{v}|globe|all|mse")) for v in t["vars"]}
        elif t["metric"] == "rmse":
            terms[name] = {"value": np.sqrt(g(f"f|{t['truth']}|{t['var']}|globe|all|mse"))}
        elif t["metric"] == "ets":
            parts = []
            for thr in t["thresholds_mm_per_day"]:
                parts.append(_ets(*(g(f"r|all|{thr:g}|{k}") for k in "abcd")))
            terms[name] = {"value": np.mean(parts, axis=0)}
    return terms


def term_skill(name: str, term: dict[str, np.ndarray], scorer: dict) -> np.ndarray | None:
    refs = scorer["references"]
    if refs.get("status") != "frozen":
        return None
    ref = refs["values"][name]
    metric = scorer["terms"][name]["metric"]
    if metric in ("acc", "ets"):
        return (term["value"] - ref) / (1.0 - ref)
    if isinstance(ref, dict):     # a two-variable term: the mean of its variables' skills
        return np.mean([1.0 - term[v] / ref[v] for v in term], axis=0)
    return 1.0 - term["value"] / ref


def components(keys: list[str], vals: np.ndarray) -> list[dict[str, Any]]:
    """The breakdown rows (value from row 0 of vals; the caller supplies ranges)."""

    rows = []
    idx = {k: i for i, k in enumerate(keys)}
    for k in keys:
        parts = k.split("|")
        kind = parts[-1]
        if parts[0] == "f" and kind in ("mse", "bias", "acc"):
            _, truth, var, region, lead, _ = parts
            rows.append({"metric": "rmse" if kind == "mse" else kind, "var": var, "region": region,
                         "lead_h": lead if lead == "all" else int(lead), "truth": truth, "key": k})
        elif parts[0] == "o" and kind in ("mse", "bias"):
            _, fam, var, region, lead, _ = parts
            rows.append({"metric": "rmse" if kind == "mse" else kind, "family": fam, "var": var,
                         "region": region, "lead_h": lead if lead == "all" else int(lead), "truth": fam,
                         "key": k})
        elif parts[0] == "r" and kind == "a":
            _, span, thr, _ = parts
            for metric in ("ets", "fbias"):
                rows.append({"metric": metric, "var": "rain24", "threshold_mm": float(thr), "region": "rain",
                             "lead_h": span, "truth": "gpcp", "key": f"r|{span}|{thr}"})
    return rows


def component_values(row: dict, keys: list[str], vals: np.ndarray) -> np.ndarray:
    idx = {k: i for i, k in enumerate(keys)}
    if row["metric"] in ("ets", "fbias"):
        a, b, c, d = (vals[:, idx[f"{row['key']}|{x}"]] for x in "abcd")
        if row["metric"] == "ets":
            return _ets(a, b, c, d)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (a + b) / (a + c)
    v = vals[:, idx[row["key"]]]
    return np.sqrt(v) if row["metric"] == "rmse" else v


def bootstrap_weights(n_cases: int, scorer: dict) -> np.ndarray:
    b = scorer["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(int(b["seed"])))
    draws = rng.integers(0, n_cases, size=(int(b["draws"]), n_cases))
    W = np.zeros((int(b["draws"]), n_cases))
    for i in range(n_cases):
        W[:, i] = (draws == i).sum(axis=1)
    return W


def _r(x: float, nd: int = 6):
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def score(stats_by_case: dict[str, dict[str, float]], scorer: dict, select: dict | None = None) -> dict[str, Any]:
    """The scores of a set of cases: composite, terms, components (with bootstrap 90 % ranges) and per-case values."""

    cases = sorted(stats_by_case)
    keys, plain = aggregate(stats_by_case)
    W = bootstrap_weights(len(cases), scorer)
    _, boot = aggregate(stats_by_case, W)
    lo_q, hi_q = scorer["bootstrap"]["interval"]

    def rng(arr):
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return None
        return [_r(np.percentile(arr, lo_q)), _r(np.percentile(arr, hi_q))]

    t_plain = derive(keys, plain, scorer)
    t_boot = derive(keys, boot, scorer)
    terms: dict[str, Any] = {}
    comp_plain = np.zeros(1)
    comp_boot = np.zeros(boot.shape[0])
    frozen = scorer["references"].get("status") == "frozen"
    for name, t in t_plain.items():
        entry: dict[str, Any] = {"weight": scorer["terms"][name]["weight"]}
        for v, arr in t.items():
            entry["value" if v == "value" else f"value_{v}"] = _r(arr[0])
            entry["ci90" if v == "value" else f"ci90_{v}"] = rng(t_boot[name][v])
        if frozen:
            sp = term_skill(name, t, scorer)
            sb = term_skill(name, t_boot[name], scorer)
            entry["skill"] = _r(sp[0])
            entry["skill_ci90"] = rng(sb)
            comp_plain = comp_plain + entry["weight"] * sp
            comp_boot = comp_boot + entry["weight"] * sb
        terms[name] = entry
    comps = []
    for row in components(keys, plain):
        if select and not all(row.get(k) == v or (isinstance(v, list) and row.get(k) in v)
                              for k, v in select.items()):
            continue
        v = component_values(row, keys, plain)[0]
        cb = component_values(row, keys, boot)
        n = sum(1 for c in cases if any(k.startswith(row["key"]) for k in stats_by_case[c]))
        out = {k: x for k, x in row.items() if k != "key"}
        out.update({"value": _r(v), "ci90": rng(cb), "n_cases": n})
        comps.append(out)
    per_case = {}
    for c in cases:
        kc, pv = aggregate({c: stats_by_case[c]})
        tc = derive(kc, pv, scorer)
        per_case[c] = {name: {v: _r(arr[0]) for v, arr in t.items()} for name, t in tc.items()}
        if frozen:
            comp = 0.0
            for name, t in tc.items():
                sk = term_skill(name, t, scorer)
                comp += scorer["terms"][name]["weight"] * float(sk[0])
            per_case[c]["composite"] = {"value": _r(comp)}
    return {
        "scorer": scorer["version"],
        "cases": cases,
        "composite": _r(comp_plain[0]) if frozen else None,
        "composite_ci90": rng(comp_boot) if frozen else None,
        "composite_note": None if frozen else "references pending: the composite needs the frozen reference row",
        "terms": terms,
        "components": comps,
        "per_case": per_case,
    }

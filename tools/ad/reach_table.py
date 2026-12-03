"""Write woof/ad/kernels/reach/REACH.json from a generator sweep and its card checks.

    python tools/ad/reach_table.py --sweep SWEEP.json --checks RESULTS.json [--checks ...]
                                   [--before OLD_SWEEP.json] [--label TEXT]

SWEEP.json is the per-unit record of one generator over woof's released kernel
modules (generated, refused with its first construct and line, or the first NVRTC
error); RESULTS.json are the per-kernel check receipts (G2 float64/float32, the
same-source double Taylor test, G4) on synthetic or captured inputs.  Only woof's
own core modules (woof/core/kernels/<module>.cu) enter the table: the other
engines' kernels belong to their own packages.

A kernel is offered when every check run on it passed (a kernel whose synthetic
inputs reached no active path is offered when its captured inputs passed), and
refused otherwise, with the reason.  "modules" lists, per module, the offered
kernels tools/ad/regen.py generates into woof/ad/kernels/reach/; "selftest" names
one offered kernel per physics family for ``woof adjoint-test --kernels --reach``,
newly reached ones first.  A developer tool: nothing here runs on a user's machine.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "woof" / "ad" / "kernels" / "reach" / "REACH.json"

FAMILIES = [
    ("microphysics", r"wsm|wdm|thompson|morrison|kessler|nssl|p3|tempo|fer_|_fer|gsfc|milbrandt|ntu|ishmael|sbu|"
                     r"etamp|udm|sase|ieva|(^|_)lin(_|$)|microph|hail|mp_|_mp|refl|rcon|ferrier|zhao"),
    ("pbl/turbulence", r"ysu|mynn|myj|acm2|boulac|qnse|gbm|shinhong|edmf|satmedmf|temf|pbl|keps|mrf|tke|smag|diff|"
                       r"mixing|les|deng"),
    ("surface layer", r"sfclay|sf_gfs|sfc|surface_layer|mo_|flux"),
    ("land/lake/urban", r"noah|ruc|clm|lake|pxlsm|ssib|urban|bep|soil|lsm|tmn|snow|hydro|owp|sfire|fire"),
    ("convection", r"kf|mskf|bmj|gf_|gf\.|^gf|gfl|sas|tiedtke|cu_|cumulus|grell|camzm|zm_|tdk|conv|shallow"),
    ("radiation", r"rrtm|cam3|goddard|gfdl|dudhia|swrad|lwrad|mcica|flg|aer_opt|solar|radiat|aerosol|co2|ozone|"
                  r"cloud_frac|rte|planck|gas"),
    ("gravity-wave drag", r"gwd|gwdo|terrain_drag|orog"),
    ("ocean/waves/ice", r"ocean|wave|surge|seaice|pwp|tc_|spray|mixed_layer"),
    ("diagnostics/output", r"afwa|diag|output|dbz|product|uh_|storm|record|validation|history|digest|tracking|"
                           r"interp|post|sound|vis|capture|manifest"),
    ("dynamics/transport", r"acoust|advect|coriolis|dyn|solve|horizontal|damp|semilag|spectral|pressure|rk|_w\b|w_|"
                           r"bdy|nudg|diverg|transport|tracer|halo|partition|chem|vert|moving|balance|pool|region|"
                           r"step|stochastic|spp|init|start|iau|fdda|relax|nest|terrain|smooth|pack|borrow|column|mass"),
]


_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[/\\][^\s/\\()\"']+){2,}[/\\]([^\s/\\()\"']+)")


def clean(text: str) -> str:
    """A reason as it is kept: absolute paths of the machine that ran the check cut to the file name."""
    return _PATH.sub(lambda m: m.group(1), text or "")


def family(module: str) -> str:
    for name, rx in FAMILIES:
        if re.search(rx, module.lower()):
            return name
    return "other"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sweep", type=Path, required=True)
    ap.add_argument("--checks", type=Path, action="append", default=[])
    ap.add_argument("--before", type=Path, help="the earlier generator's sweep (marks newly reached kernels)")
    ap.add_argument("--label", default="", help="where the checks ran (card, CuPy, NVRTC)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    sweep = [r for r in json.loads(args.sweep.read_text()) if r["unit"].startswith("woof/core/kernels/")]
    before = {}
    if args.before:
        for r in json.loads(args.before.read_text()):
            if r["unit"].startswith("woof/core/kernels/"):
                before[r["unit"]] = r["outcome"]
    checks = {}
    for path in args.checks:
        for c in json.loads(path.read_text()):
            checks.setdefault((c["unit"], c["kernel"]), []).append(c)

    kernels, modules = [], []
    for r in sorted(sweep, key=lambda r: r["unit"]):
        module = r["unit"].split("/")[-1][:-3]
        names = r.get("generated") or sorted(set(r.get("kernels") or []))
        newly = before.get(r["unit"]) != "compiles"
        offered_here = []
        for k in names:
            e = {"module": module, "kernel": k, "family": family(module)}
            if r["outcome"] == "refused":
                e["status"], e["reason"] = "refused", "the generator refuses the module: " + (r.get("refusals") or ["?"])[0]
            elif r["outcome"] in ("tl-compile-fails", "ad-compile-fails"):
                mode = "tangent-linear" if r["outcome"].startswith("tl") else "adjoint"
                e["status"], e["reason"] = "refused", f"the generated {mode} file does not compile (NVRTC): {r.get('error', '')}"
            elif r["outcome"] != "compiles":
                e["status"], e["reason"] = "refused", f"{r['outcome']}: {r.get('error', '')}"
            else:
                runs = checks.get((r["unit"], k), [])
                verdicts = {c.get("inputs", "synthetic"): c for c in runs}
                passed = [c for c in runs if c["verdict"] == "CORRECT"]
                failing = [c for c in runs if c["verdict"] not in ("CORRECT", "NOT EXERCISED")]
                if passed and not failing:
                    e["status"], e["reason"] = "offered", ""
                    e["newly_reached"] = newly
                    offered_here.append(k)
                elif not runs:
                    e["status"], e["reason"] = "refused", "not checked"
                elif failing:
                    c = failing[0]
                    e["status"] = "refused"
                    e["reason"] = f"{c['verdict']} on {c.get('inputs', 'synthetic')} inputs: {c.get('reason', '')}"
                else:
                    e["status"] = "refused"
                    e["reason"] = ("NOT EXERCISED: the inputs checked reach no active path in this kernel "
                                   "(derivative exactly zero), so there is no evidence either way")
                e["checks"] = {
                    inp: {"verdict": c["verdict"],
                          "G2_float64": (c.get("G2_float64") or {}).get("relative"),
                          "G2_float32": (c.get("G2_float32") or {}).get("relative"),
                          "G3": (c.get("G3") or {}).get("outcome"),
                          "G4": (c.get("G4") or {}).get("holds"),
                          "tie_float32_float64": c.get("tie_float32_float64"),
                          "grid": c.get("grid"), "block": c.get("block"),
                          "tape_peak_nodes": c.get("tape_peak_nodes")}
                    for inp, c in verdicts.items()}
            e["reason"] = clean(e.get("reason", ""))
            kernels.append(e)
        if offered_here:
            modules.append({"module": module, "kernels": offered_here})

    selftest, seen = [], set()
    # newly reached first; then the most substantial (the longest tape) that a self-test runs quickly
    def peak(e):
        return e["checks"].get("synthetic", {}).get("tape_peak_nodes") or 0
    pool = sorted((e for e in kernels if e["status"] == "offered" and 0 < peak(e) <= 4096
                   and "probe" not in e["kernel"]),
                  key=lambda e: (not e.get("newly_reached"), -peak(e), e["module"], e["kernel"]))
    for e in pool:
        if e["family"] not in seen and "synthetic" in e["checks"]:
            seen.add(e["family"])
            selftest.append({"family": e["family"], "module": e["module"], "kernel": e["kernel"]})
    counts = {}
    for e in kernels:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    table = {
        "what": ("woof's own kernels through woof.ad's generator, kernel by kernel: offered (derivative "
                 "kernels in this folder, every check passed) or refused (with the reason). Experimental, "
                 "opt-in: woof.ad.reach; docs/ad.md, Reach. Made by tools/ad/reach_table.py."),
        "checks": ("per kernel, in its own process: dot test float64 (<= 1e-12) and float32; same-source "
                   "double-precision Taylor test (woof.ad.gates, 15 sizes); two adjoint runs the same bytes; "
                   "zero in, zero out"),
        "checked_on": args.label,
        "counts": counts,
        "modules": modules,
        "selftest": sorted(selftest, key=lambda s: s["family"]),
        "kernels": kernels,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"reach_table: {counts}; {len(modules)} modules; selftest {len(selftest)} families -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

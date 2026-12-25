"""Validate benchmark receipts and regenerate the Markdown page using the standard library."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "benchmarks/gfs-v17-and-hrrrv5.v1.json"
PAGE = ROOT / "docs/benchmark-ledger.md"
FIELDS = set("""id suite mesh spacing_km cells levels step_s cycle precision mode cache cards
ranks card_name card_memory_gb forecast_hours first_output_s last_output_closed_s last_output_mtime_s
steady_s_per_fh steady_hours statistic steady_includes_output minutes_per_forecast_day
command_wall_s peak_mib_per_card nonfinite_count nonfinite_scope engine_commit hex_commit
protocol receipt receipt_sha256 reservation reservation_evidence untraced""".split())


def checked_receipt(entry, directory):
    name = Path(entry["receipt"])
    if name.is_absolute() or ".." in name.parts:
        raise ValueError(f"invalid receipt path {name}")
    raw = (directory / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["receipt_sha256"]:
        raise ValueError(f"receipt checksum differs for {name}")
    evidence = json.loads(raw)
    hashes = evidence["source_sha256"]
    if not hashes or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()):
        raise ValueError(f"missing source hashes in {name}")
    return evidence


def validate(row, directory):
    missing = FIELDS - row.keys()
    if missing:
        raise ValueError(f"missing benchmark fields {sorted(missing)}")
    evidence = checked_receipt(row, directory)
    if evidence["run"] != {k: v for k, v in row.items() if k not in ("receipt", "receipt_sha256")}:
        raise ValueError(f"row differs from its receipt: {row['id']}")
    if row["mode"] not in ("default", "fast") or row["reservation"] not in ("RESERVED-CARD", "SHARED-CARD"):
        raise ValueError("invalid mode or reservation")
    for key in ("id", "suite", "mesh", "cycle", "precision", "protocol", "reservation_evidence"):
        if not row[key]:
            raise ValueError(f"missing {key}")
    for key in ("engine_commit", "hex_commit"):
        if row[key] is None and row["reservation"] == "SHARED-CARD":
            continue
        if not re.fullmatch("[a-f0-9]{7,40}", row[key] or ""):
            raise ValueError(f"missing {key}")
    if row["cache"] not in (None, "reused", "cold", "warm"):
        raise ValueError("invalid cache state")
    if row["untraced"] is not None and type(row["untraced"]) is not bool:
        raise ValueError("invalid trace status")
    for key in ("first_output_s", "last_output_closed_s", "last_output_mtime_s", "command_wall_s"):
        value = row[key]
        if value is not None and not (math.isfinite(value) and value >= 0):
            raise ValueError(f"invalid {key}")
    for key in ("cells", "levels", "step_s", "cards", "ranks", "forecast_hours"):
        if row[key] <= 0:
            raise ValueError(f"invalid {key}")
    if row["reservation"] == "RESERVED-CARD" and not (
        "reservation" in evidence["source_sha256"] and row["card_name"] and row["card_memory_gb"]
    ):
        raise ValueError("missing allocation or hardware receipt")
    if row["reservation"] == "RESERVED-CARD" and row["untraced"] is True:
        if not {"command", "telemetry"} <= evidence["source_sha256"].keys():
            raise ValueError("missing command or telemetry evidence")
    peaks = row["peak_mib_per_card"]
    if peaks is not None and (len(peaks) != row["cards"] or any(v <= 0 for v in peaks)):
        raise ValueError("expected one memory peak per card")
    rate = row["steady_s_per_fh"]
    if rate is not None:
        lo, hi = row["steady_hours"]
        if not (0 < lo <= hi <= row["forecast_hours"] and row["statistic"] and rate > 0
                and math.isclose(row["minutes_per_forecast_day"], rate * 0.4, abs_tol=1e-5)):
            raise ValueError("invalid steady rate, coverage or conversion")
    elif any(row[k] is not None for k in ("steady_hours", "statistic", "minutes_per_forecast_day")):
        raise ValueError("rate missing for reported statistic")
    if row["nonfinite_count"] is not None and (row["nonfinite_count"] < 0 or not row["nonfinite_scope"]):
        raise ValueError("invalid non-finite count or scope")


def num(value):
    return "" if value is None else f"{value:,.2f}".rstrip("0").rstrip(".")


def hours(span):
    if not span:
        return ""
    return str(span[0]) if span[0] == span[1] else f"{span[0]}–{span[1]}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(map(str, r)) + " |" for r in rows], ""]


def link(r, name):
    return f"[{name}](../benchmarks/{r['receipt']})"


def _filled(source):
    """The prose of ``source``. An unfilled slot would print on the public page as if it were a result; what is not
    measured is stated in the file's prose, so the page is regenerated from it and never edited by hand."""

    section = source.read_text().rstrip()
    slot = re.search(r"\[measured:[^\]]*\]|\bTODO\b", section)
    if slot:
        raise ValueError(f"unfilled measurement slot in {source.name}: {slot.group(0)}")
    return section


def render(path):
    ledger = json.loads(path.read_text())
    if ledger["version"] != 1:
        raise ValueError("unsupported benchmark schema")
    runs = ledger["runs"]
    if len({r["id"] for r in runs}) != len(runs):
        raise ValueError("duplicate run id")
    for r in runs:
        validate(r, path.parent)
    comparison = checked_receipt(ledger["comparison"], path.parent)
    diff = comparison["fields"]
    regional = comparison["comparison_3km"]["hex"][:9]
    text = ["# GPU forecast benchmarks: the ledger", "", "The measurements below were made on earlier releases, each with its receipt. The recipe for the current speed rows is [benchmarks.md](benchmarks.md).", "",
            "The global benchmarks use the 21 May 2024 00 UTC cycle and hourly history output. "
            "The regional case covers southern California on 30 November 2026 at 12 UTC. "
            "Cold runs start with empty kernel caches. Warm runs repeat the forecast with those caches populated.", "",
            "Experimental fast mode (`GPUWM_FWD_SPEED=1`) uses binary32 GFS physics state, faster physics and dynamics kernels, "
            "and a faster history writer. The binary32 pool can also run by itself with the speed switch off. "
            f"In the experimental 60 km comparison the root-mean-square difference from default at hour 24 was {diff['60-24-u10']['rms_d']:.2f} m/s "
            f"in the eastward 10 m wind and {diff['60-24-surface_pressure']['rms_d']:.1f} Pa in surface pressure. "
            f"Accumulated convective rain differed by {diff['60-6-rainc']['rms_d']:.2f} mm at hour 6 and "
            f"{diff['60-24-rainc']['rms_d']:.2f} mm at hour 24. "
            f"On the 30 km two-card build at hour 6, the RMS differences were {diff['30-6-u10']['rms_d']:.3f} m/s "
            f"in eastward 10 m wind and {diff['30-6-surface_pressure']['rms_d']:.2f} Pa in surface pressure. "
            f"On the 3 km regional mesh with hex revision {regional}, the RMS potential-temperature difference at hour 1 was "
            f"{diff['3-1-theta-' + regional]['rms_d']:.4f} K. "
            "[Field comparison](../benchmarks/receipts/field-differences.json)", "",
            "Every timing in the tables comes from an untraced run on reserved cards. In the ledger, SHARED-CARD also covers submissions whose reservation could not be verified. Blank cells have no qualifying measurement. "
            "The default and fast columns report mean seconds per forecast hour over the stated window. The day projection multiplies the hourly statistic by 24 and converts to minutes. Step sums exclude startup and file writing. Hourly publication intervals include writing. "
            "Both output clocks start at command launch. Historical runs used final file modification times as a proxy for completion. "
            "New runs observe writer closes and atomic renames. If a file arrives from outside the watched directory or by a hard link, its publication time supplies the output clock and its close time stays empty. The regional runs include history, diagnostics and the vertical grid. Peak memory is sampled once per second on each card from launch to the last output; later samples are recorded but not required.", ""]
    valid = [r for r in runs if r.get("run_status", "complete") == "complete" and r["reservation"] == "RESERVED-CARD" and r["untraced"] is True and r["nonfinite_count"] in (0, None)]
    for suite, km in (("gfs_v17", 60), ("gfs_v17", 30), ("gfs_v17", 15), ("hrrrv5", 3)):
        text.extend([f"## {suite} at {km} km", ""])
        mesh_runs = [r for r in valid if r["suite"] == suite and r["spacing_km"] == km]
        forecast = [r for r in mesh_runs if not r["protocol"].startswith("checkpoint")]
        pairs = defaultdict(dict)
        for r in forecast:
            # Precision changes by design in fast mode. A pool-only default is a different baseline.
            baseline = "pool only" if r["mode"] == "default" and r["precision"] == "binary32" else "standard"
            key = tuple(r[k] for k in ("mesh","levels","step_s","ranks","cards","card_name","card_memory_gb","cycle",
                        "forecast_hours","cache","protocol","statistic","steady_includes_output","engine_commit","hex_commit"))
            key += (tuple(r["steady_hours"] or ()), baseline)
            pair = pairs[key]
            if r["mode"] in pair:
                pairs[key + (r["id"],)][r["mode"]] = r
            else:
                pair[r["mode"]] = r
        # A verified pool-only baseline can share the corresponding fast arm.
        # Keep both baselines explicit when the binary64 and binary32 timings both exist.
        for key, pair in pairs.items():
            if key[-1] == "pool only":
                fast = pairs.get(key[:-1] + ("standard",), {}).get("fast")
                if fast is not None:
                    pair["fast"] = fast
        speeds, clocks = [], []
        shown = set()
        for pair in pairs.values():
            row = pair.get("default") or pair["fast"]
            d = pair.get("default", {}).get("steady_s_per_fh")
            f = pair.get("fast", {}).get("steady_s_per_fh")
            receipt = " / ".join(link(r, r["mode"]) for r in pair.values())
            span = row["steady_hours"]
            # A rate row is drawn only when at least one arm has a qualifying rate.
            if d is not None or f is not None:
                speeds.append([row["cache"] or "", row["levels"], "pool only" if row["mode"] == "default" and row["precision"] == "binary32" else "standard", row["cards"], hours(span),
                               num(d), num(f), f"{d/f:.2f}×" if d and f else "", row["hex_commit"][:9], receipt])
            for r in pair.values():
                if r["id"] in shown:
                    continue
                shown.add(r["id"])
                last = r["last_output_closed_s"] or r.get("last_output_published_s") or r["last_output_mtime_s"]
                if r["first_output_s"] is None and last is None and not r["peak_mib_per_card"]:
                    continue
                clocks.append([link(r, r["mode"]), r["cache"] or "", r["forecast_hours"], r["precision"],
                               num(r["first_output_s"]), num(last),
                               num(r["minutes_per_forecast_day"]), " / ".join(f"{v:,}" for v in r["peak_mib_per_card"] or []),
                               r["hex_commit"][:9]])
        if km == 60:
            text += ["A ratio requires both modes on the same engine and hex revisions. "
                     "The 127-level run has a finite-output receipt and no qualifying timing. The archived pool-only timings used shared allocations. "
                     "[127-level release receipt](../benchmarks/receipts/global-60-l127.json) · [Earlier 127-level run](../benchmarks/receipts/submitted-60-l127.json) · "
                     "[Binary32 pool receipt](../benchmarks/receipts/global-60-pool-straight.json)", ""]
        if km == 30:
            text += ["The two-card comparison uses the shape-enabled build recorded in both receipts. "
                     "Each ratio divides the default mean hourly step sum by the fast mean over the same forecast hours.", ""]
        if km == 15 and mesh_runs:
            text += ["The runs in the tables use the binary32 pool (`WOOF_GFS_V17_FP32_POOL=1`) with the speed switch off."
                     + (" Their forecast files were not kept, so they have no non-finite count."
                        if any(r["nonfinite_count"] is None for r in mesh_runs) else ""), ""]
        if km == 15:
            text += ["The requested four-card mesh has 2,621,442 cells, 55 levels and a 90 s step. The submitted warm runs used the binary32 pool on four 96 GB cards. Their run receipts omit the allocation grant and installed revisions. The binary64 default arm exited before writing a forecast. Fast mode at 15 km is not part of 0.7.0. [Pool only](../benchmarks/receipts/m15-base-fp32pool-warm.json) · [Fast](../benchmarks/receipts/m15-cand-fast-warm.json) · [Default refusal](../benchmarks/receipts/m15-cand-off-refusal.json)", ""]
        if km == 3 and mesh_runs:
            short = sorted({r["hex_commit"][:9] for r in mesh_runs if r["forecast_hours"] == 1})
            rated = [r for r in mesh_runs if r["steady_s_per_fh"] is not None]
            prose = []
            if short:
                prose.append(f"The runs of hex revision{'s' if len(short) > 1 else ''} {' and '.join(short)} are one-hour forecasts. "
                             "They give output clocks and peak memory. A steady rate requires a second forecast hour.")
            if rated:
                revs = sorted({r["hex_commit"][:9] for r in rated})
                lengths = sorted({r["forecast_hours"] for r in rated})
                statistic = ("mean hourly history publication intervals, so they include writing"
                             if all(r["steady_includes_output"] for r in rated) else "mean hourly step sums")
                prose.append(f"The runs of hex revision{'s' if len(revs) > 1 else ''} {' and '.join(revs)} are "
                             f"{' and '.join(map(str, lengths))}-hour forecasts. Their rates are {statistic}. "
                             "Their inputs were prepared from the same GFS cycle with `woof hex regional --point 34.0,-118.3 "
                             "--fine-dx-m 3000 --background-km 96 --radius-km 324 --source gfs --cycle 2026-11-30T12 --hours 3 "
                             "--forecast-arg=--physics-suite=hrrrv5 --skip forecast --skip products`.")
            prose.append(f"Fast mode admits this mesh on one card from hex revision {regional}.")
            prose.append(f"During the {regional} runs, the host processors also served a four-card job on other cards.")
            text += [" ".join(prose), ""]
        if km == 3 and not mesh_runs:
            text += ["The regional case has 59,419 cells, 59 levels and a 15 s step. Its one-hour trials used shared allocations. "
                     "A steady rate also requires a second forecast hour.", ""]
        proof = [r for r in mesh_runs if r["protocol"].startswith("checkpoint")]
        # A section without a drawn row keeps its prose only.
        if speeds or clocks or proof:
            r = mesh_runs[0]
            levels = {x["levels"] for x in mesh_runs}
            shape = f"{r['mesh']}, {r['cells']:,} cells, " + (f"{r['levels']} levels, " if len(levels) == 1 else "") + f"{r['step_s']} s step."
            text.extend([f"{shape} The runs used {r['card_name']} cards ({r['card_memory_gb']} GB each)."
                         if len({(r['card_name'],r['card_memory_gb']) for r in mesh_runs}) == 1
                         else f"{shape} Card models are listed in the individual receipts.", ""])
        if speeds:
            text += table(["Cache","Levels","Configuration","Cards","Forecast hours","Default s/h","Fast s/h","Default / fast","Hex revision","Receipts"], speeds)
        if clocks:
            text += table(["Mode","Cache","Run length (h)","State","First output (s)","Last output (s)","Steady min/day","Peak MiB per card","Hex revision"], clocks)
        # Prose about one section's measurements that is not a table row: benchmarks/<suite>-<km>km.md.in, verbatim,
        # under the same unfilled-slot rule as the Kentucky section. The page is generated, so a paragraph added to
        # docs/benchmark-ledger.md by hand is lost at the next render.
        note = path.parent / f"{suite}-{km}km.md.in"
        if note.is_file():
            text += [_filled(note), ""]
        if proof:
            text += ["The partition proof includes checkpoint and boundary checks. A reused cache has an unknown warm-up history. "
                     "Rates are medians of complete hourly step sums after the first integrated hour in each invocation.", ""]
            text += table(["Hex revision","Ranks / cards","Run","Cache","Hours","Median s/h","Peak MiB per card"], [
                [link(r,r["hex_commit"][:9]),f"{r['ranks']} / {r['cards']}",r["protocol"].split(",")[0],r["cache"],
                 hours(r["steady_hours"]),num(r["steady_s_per_fh"])," / ".join(f"{v:,}" for v in r["peak_mib_per_card"])] for r in proof])
    kentucky = path.parent / "kentucky-regional.md.in"
    if kentucky.is_file():
        text += [_filled(kentucky), ""]
    text += ["## Repeat a run", "",
             "`tools/bench/run_row.py` is a repository tool: it needs source checkouts of both trees. From the hex repository, use the forecast environment built from the two revisions in the receipt. "
             "Set `BENCH_LEASE` to the allocation name, `BENCH_POOL` to the exclusive GPU pool runner, `BENCH_GEOG` to the staged geography directory, and "
             "`BENCH_ENGINE_SOURCE` and `BENCH_HEX_SOURCE` to the matching source checkouts. Point `WOOF_HEX_GLOBAL_CACHE` at the populated mesh and static cache. "
             "This example measures two forecast days of computation in two separate 24-hour invocations, one cold and one warm.", "",
             "```sh", "python3 tools/bench/run_row.py --km 60 --hours 24 --mode fast --host-mib 48000 --out results/60-fast", "```", "",
             "The runner writes a command log, file events, per-card telemetry, receipts and run rows. Use a fresh output directory per pair. "
             "Copy the emitted receipts into `benchmarks/receipts/` and append the entries from `rows.json` to the ledger’s `runs` array. " "For the regional deck, set `BENCH_REGIONAL` to its input directory. Run `python3 tools/bench/run_row.py --help` for the deck layout and rank options. "
             "Regenerate this page with `python3 tools/bench/render_benchmarks.py`; `--check` compares it with the committed page. "
             "The Kentucky section comes from `benchmarks/kentucky-regional.md.in`, and the renderer refuses that file while it holds an unfilled measurement slot. [Machine-readable measurements](../benchmarks/gfs-v17-and-hrrrv5.v1.json)", ""]
    return "\n".join(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--output", type=Path, default=PAGE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render(args.table)
    if args.check:
        if content != args.output.read_text():
            raise SystemExit("benchmark page is stale")
    else:
        args.output.write_text(content)

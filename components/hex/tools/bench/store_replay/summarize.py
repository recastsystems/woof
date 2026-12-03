"""store_replay summarize: the results rows as a table, each judged against budgets.json.

  summarize.py WORK/results.jsonl [--label L] [--reference LABEL]

With --reference, each row's hash table is compared with the reference label's run of the same row, mode and
threads (compare.py), and the byte column reads equal/total. A row's verdict is PASS only when its hour is inside
every budget, ECAPE reads 0 with no --heavy, no call failed, and (when compared) every file is equal.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--label", default=None)
    p.add_argument("--reference", default=None)
    a = p.parse_args(argv)
    budgets = json.loads((HERE / "budgets.json").read_text())
    rows = [json.loads(l) for l in Path(a.results).read_text().splitlines() if l.strip()]
    ref = {(r["row"], r["mode"], r["threads"]): r for r in rows if a.reference and r["label"] == a.reference}
    if a.label:
        rows = [r for r in rows if r["label"] == a.label]
    print(f"{'label':14s} {'row':5s} {'mode':8s} {'T':>3s} {'load':>5s} {'start':>6s} {'conv':>6s} {'imp':>6s} "
          f"{'keep':>6s} {'draw':>6s} {'pack':>6s} {'hour':>6s} {'cpu':>7s} {'rssG':>5s} {'ecape':>5s} "
          f"{'tilesMB':>8s} {'diskMB':>7s} {'bytes':>11s} verdict")
    for r in rows:
        b = budgets.get(r["row"], {})
        for h, st in sorted(r["hours"].items(), key=lambda kv: int(kv[0])):
            g = lambda k, f="wall": (st.get(k) or {}).get(f)
            why = []
            hour = g("hour")
            if r["mode"] == "tiles":
                # The tile stage alone: no budget of its own (the hour's budget is keep + tiles); shown, not judged.
                b = {}
            cpu = g("hour", "cpu")
            rss = g("hour", "rss_gb_max")
            if hour is None or hour > b.get("hour_wall_s", 1e9):
                why.append(f"hour {hour} s > {b.get('hour_wall_s')}")
            if cpu is None or cpu > b.get("cpu_s", 1e9):
                why.append(f"cpu {cpu} > {b.get('cpu_s')}")
            if rss is None or rss > b.get("rss_gib", 1e9):
                why.append(f"rss {rss} > {b.get('rss_gib')}")
            if r["ecape"]["seconds"] > 0 or r["ecape"]["heavy_flag_given"]:
                why.append(f"ECAPE {r['ecape']['seconds']} s")
            if r["failed_calls"] or r["rc"] != 0 or r["guard"]:
                why.append(f"rc {r['rc']} guard {r['guard']} failed {len(r['failed_calls'])}")
            bytes_col = "-"
            other = ref.get((r["row"], r["mode"], r["threads"]))
            if other is not None and other is not r:
                done = subprocess.run([sys.executable, str(HERE / "compare.py"), f"{other['out']}/hashes.json",
                                       f"{r['out']}/hashes.json"], capture_output=True, text=True)
                total = [l for l in done.stdout.splitlines() if l.startswith("TOTAL")]
                bytes_col = total[0].split()[1] + "/" + total[0].split()[3] if total else "?"
                if done.returncode != 0:
                    why.append("bytes differ")
            startup = (r.get("startup") or {}).get("wall")
            print(f"{r['label'][:14]:14s} {r['row']:5s} {r['mode']:8s} {r['threads']:3d} {r['load']['max']:5.0f} "
                  f"{startup if startup is not None else '-':>6} {g('convert') or '-':>6} {g('import') or '-':>6} "
                  f"{g('keep') or '-':>6} {g('draw') or '-':>6} {g('pack') or '-':>6} {hour or '-':>6} "
                  f"{cpu or '-':>7} {rss or '-':>5} {r['ecape']['seconds']:5.1f} "
                  f"{r['tile_bytes_listed'] / 1e6:8.1f} {r['tile_bytes_on_disk'] / 1e6:7.1f} {bytes_col:>11s} "
                  f"{('shown (tile stage alone)' if r['mode'] == 'tiles' else 'PASS') if not why else 'FAIL: ' + '; '.join(why)}")
        if r.get("follow"):
            print(f"    follow lag per hour (mark to tile marker, s): {r['follow']['lag_seconds']} "
                  f"(frames every {r['follow']['step_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

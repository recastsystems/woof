#!/usr/bin/env python3
"""Write the gradient-window table of docs/hillclimb-investigate.md from data/gfs-v17-gradient-windows.v1.json, the list the commands read.

    python tools/build_gradient_windows.py            write it
    python tools/build_gradient_windows.py --check    exit 1 when the guide's table is not the data's
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/hexcore/data/gfs-v17-gradient-windows.v1.json"
if not DATA.is_file():   # (WOOF) the package is woof/hex at the root of the tree that folds it in
    DATA = ROOT.parents[1] / "woof/hex/data/gfs-v17-gradient-windows.v1.json"
GUIDE = ROOT / "docs/hillclimb-investigate.md"
BEGIN, END = "<!-- gradient windows: begin (tools/build_gradient_windows.py) -->\n", "<!-- gradient windows: end -->\n"


def table(rows: list[dict]) -> str:
    lines = ["| command | mesh | quantity | longest window | card memory free | run |", "|---|---|---|---|---|---|"]
    for r in rows:
        minutes = r["steps"] * r["dt_s"] / 60
        line = (f"| `{r['door']}` | {r['dx_km']} km | {', '.join(f'`{m}`' for m in r['metrics']) if r['metrics'] else 'any'} | "
                f"{f'{minutes / 60:g} h' if minutes >= 60 else f'{minutes:g} minutes'} | {r['card_free_mib']:,} MiB | {r['run']} |")
        lines.append(line)
    return "\n".join(lines) + "\n"


def page(text: str, rows: list[dict]) -> str:
    head, rest = text.split(BEGIN)
    return head + BEGIN + table(rows) + END + rest.split(END)[1]


def main(argv: list[str]) -> int:
    rows, text = json.loads(DATA.read_text(encoding="utf-8"))["runs"], GUIDE.read_text(encoding="utf-8")
    new = page(text, rows)
    if "--check" in argv:
        print("the guide's table is the data's" if new == text else "docs/hillclimb-investigate.md: run tools/build_gradient_windows.py")
        return int(new != text)
    GUIDE.write_text(new, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

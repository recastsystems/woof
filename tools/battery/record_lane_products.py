"""Keep every list that says which maps a forecast file can draw true to the renderer.

    python -m tools.battery.record_lane_products          rewrite the manual's list from the renderer
    python -m tools.battery.record_lane_products --check  exit 1 and name each disagreement

The renderer owns the list.  Three places repeat part of it for a reader: the packaged record of what is not drawn
(``woof/data/tui/research-diagnostics.json``), the plot presets, and the manual.  For weeks the record and the manual
said gusts, visibility, precipitation type and heat index could not be mapped while ``woof render`` drew them, and no
preset asked for a gust.  ``tests/test_lane_products_agree_with_renderer.py`` runs the check in the release suite.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
MANUAL = "docs/public/CLI-USER-MANUAL.md"
BEGIN = "<!-- maps of a forecast file: written by tools/battery/record_lane_products.py -->"
END = "<!-- end of the maps of a forecast file -->"


def renderer_list() -> dict:
    """The renderer's own answer for a WOOF-ArWen history file: ``products`` and ``unavailable``."""

    from woof import bridges
    from woof.runplan import render_catalog

    with bridges.inspection_only():
        catalog = render_catalog()
    local = catalog.get("local_run")
    if not isinstance(local, dict) or not local.get("products"):
        raise SystemExit(f"the renderer gave no list for a forecast file: {catalog.get('error') or catalog}")
    return local


def problems(local: dict, record: dict, presets: list[dict]) -> list[str]:
    """Every statement of the record and the presets that the renderer's list contradicts."""

    drawn = {row["name"] for row in local["products"]}
    found = [f"{name} is recorded as not drawn, and the renderer draws it" for name in record["unavailable"]
             if name in drawn]
    found += [f"{name} is recorded as drawn, and the renderer does not draw it" for name in record["products"]
              if ":" not in name and name not in drawn]
    for preset in presets:
        found += [f"the {preset['id']} preset asks for {name}, and the renderer does not draw it"
                  for name in preset["products"] if ":" not in name and name not in drawn]
    return found


def manual_block(local: dict, record: dict) -> str:
    """The manual's list: what each forecast hour can draw, what needs a window, and what is not drawn."""

    first, windowed = [], []
    for row in sorted(local["products"], key=lambda row: row["name"]):
        hour = int(row.get("minimum_hour") or 0)
        (windowed if hour else first).append(f"`{row['name']}`" + (f" ({hour} h)" if hour else ""))
    rows = "\n".join(f"| `{name}` | {reason} |" for name, reason in sorted(record["unavailable"].items()))
    return (f"{BEGIN}\n\n**Drawn from any saved hour** ({len(first)}): {', '.join(first)}.\n\n"
            f"**Drawn once their window closes** ({len(windowed)}; the hour it first closes): {', '.join(windowed)}.\n\n"
            f"**Not drawn from a forecast file:**\n\n| Name | Why, and what to use |\n|---|---|\n{rows}\n\n{END}")


def split_manual(text: str) -> tuple[str, str, str]:
    head, begin, rest = text.partition(BEGIN)
    body, end, tail = rest.partition(END)
    if not begin or not end:
        raise SystemExit(f"{MANUAL} has lost the lines that mark its list of maps")
    return head, begin + body + end, tail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    from woof.tui_products import lane_capabilities, presets

    local, record = renderer_list(), lane_capabilities()
    found = problems(local, record, presets()["presets"])
    path = ROOT / MANUAL
    head, now, tail = split_manual(path.read_text(encoding="utf-8"))
    wanted = manual_block(local, record)
    if args.check:
        if now != wanted:
            found.append(f"{MANUAL}: its list of maps is not the renderer's; run python -m "
                         "tools.battery.record_lane_products")
    elif now != wanted:
        path.write_text(head + wanted + tail, encoding="utf-8", newline="\n")
        print(f"rewrote the list of maps in {MANUAL}")
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())

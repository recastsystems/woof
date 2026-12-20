#!/usr/bin/env python3
"""Write a generated-model row of ``woof/hex/earth2_init_rows.json`` from the installed engine's model row.

A hex row mirrors the engine row it runs (``woof/authorities/earth2-models.v1.json``): ``generation_preflight``
refuses unless the channel list, the composition profile, the weights revision and the weight licence are the engine's,
byte for byte. This tool copies them, binds every channel by the table's own vocabulary (each channel name is bound the
same way in every row: ``t500`` -> TT at 50000 Pa, ``z500`` -> GHT from geopotential, ``t2m`` -> TT at the surface; a
channel no row binds yet is excluded with the table's standard reason), and takes the hex-only words (decode, first
guess, surface policy, members, role) from ``--like``, an existing hex row. ``--set KEY=JSON`` sets any top-level key or
``generation.KEY`` of the written row. No model has code of its own: a new model is this command and a review of the
row it prints.

    python tools/earth2_hex_row.py weathernext2 --like earth2-fcn3 \
        --set 'display_name="WeatherNext 2 generated forecast"' --copy upper_air_donor=ifs-gfs-top --write

THE BREAKAGE THIS PREVENTS: the WN2 rows were hand-copied from an engine row that was later replaced (the Cyclones
checkpoint behind earth2studio), so the hex rows named a class, a checkpoint and a start the engine no longer runs, and
every start would have been refused at the preflight.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

ROWS = Path(__file__).resolve().parents[1] / "src" / "hexcore" / "earth2_init_rows.json"
EXCLUDED = ("not consumed by the pressure-column hex initialization contract; surface and soil come from the "
            "declared physical donor")


def vocabulary(document: dict) -> dict[str, dict]:
    """Every channel's binding as the table writes it (one per channel name; the tool refuses a table with two)."""
    seen: dict[str, dict] = {}
    for row in document["sources"]:
        for binding in (row.get("generation") or {}).get("bindings", ()):
            if binding.get("field") is None:
                continue
            known = seen.setdefault(binding["channel"], binding)
            if known != binding:
                raise SystemExit(f"channel {binding['channel']} is bound two ways in {ROWS.name}; settle it first")
    return seen


def build(document: dict, key: str, engine_row: dict, like: dict, *, row_id: str, code_licence: dict) -> dict:
    known = vocabulary(document)
    channels = list(engine_row["channels"])
    bindings = [dict(known[name]) if name in known else {"channel": name, "field": None, "reason": EXCLUDED}
                for name in channels]
    step = int(engine_row["step_hours"])
    weights = engine_row.get("weights") or {}
    row = copy.deepcopy(like)
    row.pop("refusal", None)
    row.update({"id": row_id, "aliases": [], "engine_source_id": f"earth2-{key}",
                "display_name": f"{engine_row.get('name', key)} generated forecast",
                "grid": engine_row.get("grid", like.get("grid"))})
    row["license"] = {"code": dict(code_licence),
                      "weights": {"name": weights.get("licence"),
                                  "source": weights.get("metadata_url") or weights.get("uri")},
                      "default_enabled": bool(like["license"].get("default_enabled"))}
    generation = dict(like["generation"])
    generation.update({"model": key, "profile": engine_row["profile"],
                       "ic_source": engine_row.get("initial_condition_source", generation.get("ic_source", "era5")),
                       "spinup_hours": step, "step_hours": step, "channels": channels, "bindings": bindings,
                       "contract_source": engine_row.get("contract_source"),
                       "weights_revision": weights.get("revision")})
    if generation["ic_source"] != "era5":
        # The ARCO band request is the ERA5 donor's (init_sources.global_surface_donor); another start has none.
        generation.pop("global_donor", None)
    row["generation"] = generation
    return row


def apply_sets(row: dict, sets: list[str]) -> None:
    """``KEY=JSON``; a dotted KEY (``license.default_enabled``) sets inside the row."""
    for item in sets:
        name, _, text = item.partition("=")
        *path, last = name.split(".")
        place = row
        for part in path:
            place = place.setdefault(part, {})
        place[last] = json.loads(text)


def apply_copies(row: dict, copies: list[str], about: dict[str, str]) -> None:
    """``KEY=ROW``: KEY copied from another row of hex's whole start-source table (``init_sources.load_table``), with
    its ``about`` replaced by ``--about KEY=TEXT`` when given (an ``about`` names the row it was written for)."""
    from woof.hex.init_sources import load_table

    rows = {row["id"]: row for row in load_table()["sources"]}
    for item in copies:
        name, _, source = item.partition("=")
        if name not in rows[source]:
            raise SystemExit(f"row {source} has no {name}")
        row[name] = copy.deepcopy(rows[source][name])
        if name in about and isinstance(row[name], dict):
            row[name]["about"] = about[name]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", help="the engine model key (woof earth2-models.v1.json models.KEY)")
    parser.add_argument("--id", default=None, help="the hex row id (default earth2-MODEL)")
    parser.add_argument("--like", required=True, help="an existing hex row whose hex-only words the new row takes")
    parser.add_argument("--code-licence", default=None, metavar="NAME=URL",
                        help="the inference code's licence and its source (default: --like's)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                        help="set a key of the written row; dotted for a nested key (license.default_enabled=true)")
    parser.add_argument("--copy", action="append", default=[], metavar="KEY=ROW",
                        help="copy KEY from another row of the whole table (upper_air_donor=ifs-gfs-top)")
    parser.add_argument("--about", action="append", default=[], metavar="KEY=TEXT",
                        help="the copied KEY's own about text")
    parser.add_argument("--write", action="store_true", help="replace or append the row in the table")
    args = parser.parse_args(argv)
    from woof.earth2_run import model_declaration

    key, engine_row = model_declaration(args.model)
    document = json.loads(ROWS.read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in document["sources"]}
    code = rows[args.like]["license"]["code"]
    if args.code_licence:
        name, _, url = args.code_licence.partition("=")
        code = {"name": name, "source": url}
    row_id = args.id or f"earth2-{key}"
    row = build(document, key, engine_row, rows[args.like], row_id=row_id, code_licence=code)
    apply_copies(row, args.copy, dict(item.partition("=")[::2] for item in args.about))
    apply_sets(row, args.set)
    print(json.dumps(row, indent=2))
    if args.write:
        index = next((i for i, existing in enumerate(document["sources"]) if existing["id"] == row_id), None)
        if index is None:
            document["sources"].append(row)
        else:
            document["sources"][index] = row
        from woof.earth2_run import TABLE
        import hashlib
        document["engine_model_table_sha256"] = hashlib.sha256(TABLE.read_bytes()).hexdigest()
        ROWS.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

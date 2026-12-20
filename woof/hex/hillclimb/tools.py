# SPDX-License-Identifier: Apache-2.0
"""The hill-climb's agent tools: one manifest, and a stdio server that speaks MCP's tools/list and tools/call.

    woof hex hillclimb tools [--json]        the manifest (name, description, input schema of every tool)
    woof hex hillclimb mcp [--climb DIR]     serve the tools over stdio (JSON-RPC 2.0, one message a line)

Every module named in ``door.WORDS`` may define ``TOOLS``: a list of ``{"name", "description", "input_schema",
"handler"}``, the handler taking the call's arguments (a dict) and returning a JSON-able dict.  The manifest is the
union, in ``door.WORDS`` order, so no module needs to know the others.  A tool's refusal comes back as a result with
``isError: true`` and the refusal's text, as MCP has it.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from typing import Any, Callable

from . import climb as C
from . import options as O
from . import recipe as R

PROTOCOL_VERSION = "2025-06-18"
SERVER = {"name": "gpuwm-hex-hillclimb", "version": "1"}


def _options(args: dict) -> dict:
    rows = O.catalogue()
    if args.get("id"):
        if args["id"] not in rows:
            raise ValueError(f"no option {args['id']!r}")
        return {"option": rows[args["id"]]}
    picked = [r for r in rows.values() if (not args.get("allowed_only", True) or r["allowed"])
              and (not args.get("cls") or r["class"] == args["cls"])
              and (not args.get("with_gradient") or r["gradient"].get("available"))]
    keep = ("id", "kind", "default", "values", "range", "choices", "class", "cost", "gradient", "conflicts",
            "description")
    doc = O.load()
    return {"bench": doc["bench"], "counts": doc["counts"], "tracks": doc["tracks"],
            "options": [{k: r[k] for k in keep if k in r} for r in picked]}


def _validate(args: dict) -> dict:
    recipe = R.load(args["recipe"], strict=False)
    if not recipe.problems and recipe.track == "ml":
        from . import ml
        if recipe.options.get("ml.form") not in ("ai-start", "ai-boundary", "hybrid"):
            try:
                ml.resolve(ml.settings(recipe.options), args.get("root"))
            except (ValueError, OSError) as exc:
                return {"valid": False, "problems": [str(exc)]}
    return {"valid": not recipe.problems, "problems": list(recipe.problems),
            **({} if recipe.problems else {"recipe_id": recipe.recipe_id, "track": recipe.track,
                                           "canonical": recipe.canonical(), "runs_with": recipe.apply()})}


def _climb(args: dict) -> C.Climb:
    return C.Climb(args.get("climb") or "hillclimb")


def _verify(args: dict) -> dict:
    try:
        from . import bench
    except ImportError as error:
        raise ValueError(f"verify needs the bench core, which this build does not carry: {error}") from None
    return bench.verify_receipt(args["receipt"], cases=args.get("cases"))


_CLIMB = {"climb": {"type": "string", "description": "climb folder (default ./hillclimb)"}}
_RECIPE = {"type": "object", "description": "a recipe (schema gpuwm-hex-hillclimb-recipe/1; see describe_options)"}

TOOLS: list[dict[str, Any]] = [
    {"name": "describe_options",
     "description": "The bench's option catalogue, generated from the engine's own tables: each option's type, "
                    "allowed values or range, default, class, cost (measured or estimated), conflicts and whether it "
                    "has a gradient. Defaults to the options a recipe may set.",
     "input_schema": {"type": "object", "properties": {
         "id": {"type": "string", "description": "one option id, e.g. mult.theta or forecast.dt"},
         "allowed_only": {"type": "boolean", "default": True},
         "cls": {"type": "string", "enum": list(O.CLASSES)},
         "with_gradient": {"type": "boolean", "default": False}}},
     "handler": _options},
    {"name": "validate_recipe",
     "description": "Check a recipe against the catalogue; returns every refusal, or its recipe_id, canonical text "
                    "and the argv and environment it runs with.",
     "input_schema": {"type": "object", "required": ["recipe"], "properties": {
         "recipe": _RECIPE, "root": {"type": "string", "description": "benchmark root for model lookup"}}},
     "handler": _validate},
    {"name": "propose",
     "description": "The climb's next recipe: the default first, then a pending gradient step on the multipliers, "
                    "then the next untried single move from the incumbent.",
     "input_schema": {"type": "object", "properties": _CLIMB},
     "handler": lambda a: _climb(a).propose().to_json()},
    {"name": "run",
     "description": "Run a recipe on dev cases (a card through the node's pool), score it with the bench's scorer "
                    "and write its receipt. Costs card time against the climb's budget; test cases are refused.",
     "input_schema": {"type": "object", "required": ["recipe"], "properties": {
         "recipe": _RECIPE, "cases": {"type": "string", "description": "dev, or dev case ids comma separated"},
         **_CLIMB}},
     "handler": lambda a: _climb(a).run(a["recipe"], a.get("cases"))},
    {"name": "score",
     "description": "Every scored recipe of the climb (composite, its bootstrap range, the paired gain over the "
                    "incumbent), or one recipe's score event.",
     "input_schema": {"type": "object", "properties": {"recipe_id": {"type": "string"}, **_CLIMB}},
     "handler": lambda a: (_climb(a).score(a["recipe_id"]) if a.get("recipe_id")
                           else {"scored": _climb(a).scored()})},
    {"name": "gradient",
     "description": "param-grad on a dev case's start: dJ/d(alpha) for the 13 gfs_v17 tendency multipliers, turned "
                    "into the gradient of a scorer component's squared bias and a capped Gauss-Newton step. A "
                    "coarse-mesh (120 km) gradient is labelled a direction only. For an existing window supply "
                    "from_dir, mesh and steps. Only individually checked fields from interrupted imports are used.",
     "input_schema": {"type": "object", "required": ["case"], "properties": {
         "case": {"type": "string"}, "recipe_id": {"type": "string"}, "component": {"type": "string"},
         "steps": {"type": "integer", "minimum": 1, "default": 2},
         "from_dir": {"type": "string"}, "mesh": {"enum": ["x1.163842", "x1.40962"]}, **_CLIMB}},
     "handler": lambda a: _climb(a).grad(a.get("recipe_id"), case=a["case"], component=a.get("component"),
                                         steps=int(a.get("steps") or 2), from_dir=a.get("from_dir"),
                                         mesh=a.get("mesh"))},
    {"name": "status",
     "description": "The climb's budget spent and left, its incumbent, the stop rule's state and its history.",
     "input_schema": {"type": "object", "properties": _CLIMB},
     "handler": lambda a: _climb(a).status()},
    {"name": "verify",
     "description": "Re-run a receipt's recipe and check every output file's SHA-256 and the scores against it "
                    "(the bench core's verify).",
     "input_schema": {"type": "object", "required": ["receipt"], "properties": {
         "receipt": {"type": "string", "description": "path of receipt.json"},
         "cases": {"type": "string"}}},
     "handler": _verify},
]


def all_tools() -> list[dict[str, Any]]:
    """TOOLS of every door.WORDS module that defines it, in door order."""
    from .door import WORDS

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for module, _adder in WORDS:
        if importlib.util.find_spec(module) is None:
            continue
        for tool in getattr(importlib.import_module(module), "TOOLS", None) or ():
            if tool["name"] in seen:
                raise ValueError(f"tool {tool['name']!r} is defined twice ({module})")
            seen.add(tool["name"])
            out.append(tool)
    return out


def manifest() -> dict[str, Any]:
    return {"server": SERVER, "tools": [{"name": t["name"], "description": t["description"],
                                         "inputSchema": t["input_schema"]} for t in all_tools()]}


def call(name: str, arguments: dict | None) -> dict[str, Any]:
    tools: dict[str, Callable[[dict], Any]] = {t["name"]: t["handler"] for t in all_tools()}
    if name not in tools:
        return {"isError": True, "content": [{"type": "text", "text": f"no tool {name!r}"}]}
    try:
        result = tools[name](dict(arguments or {}))
    except (ValueError, RuntimeError, KeyError, OSError) as error:
        return {"isError": True, "content": [{"type": "text", "text": f"{type(error).__name__}: {error}"}]}
    if hasattr(result, "to_json"):
        result = result.to_json()
    return {"content": [{"type": "text", "text": json.dumps(result, sort_keys=True, default=str)}],
            "structuredContent": json.loads(json.dumps(result, default=str))}


def serve(stdin=None, stdout=None) -> int:
    """JSON-RPC 2.0 over stdio, one message a line: initialize, tools/list, tools/call, ping.

    Run as a process (no streams given), the protocol keeps the real standard output to itself and everything else
    written to file descriptor 1 (a tool's prints, the pool runner's and the forecast's output) goes to standard
    error.  THE BREAKAGE THIS PREVENTS: a forecast's progress lines on fd 1 would be read by the client as
    malformed JSON-RPC messages and end the session."""
    import os

    if stdout is None:
        sys.stdout.flush()
        stdout = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    stdin = sys.stdin if stdin is None else stdin
    for line in stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as error:
            stdout.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                     "error": {"code": -32700, "message": str(error)}}) + "\n")
            stdout.flush()
            continue
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:          # a notification (notifications/initialized): no answer
            continue
        if method == "initialize":
            result: Any = {"protocolVersion": PROTOCOL_VERSION, "serverInfo": SERVER,
                           "capabilities": {"tools": {"listChanged": False}}}
        elif method == "tools/list":
            result = {"tools": manifest()["tools"]}
        elif method == "tools/call":
            params = msg.get("params") or {}
            result = call(params.get("name"), params.get("arguments"))
        elif method == "ping":
            result = {}
        else:
            stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid,
                                     "error": {"code": -32601, "message": f"no method {method!r}"}}) + "\n")
            stdout.flush()
            continue
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}, default=str) + "\n")
        stdout.flush()
    return 0


def _tools(args: argparse.Namespace) -> int:
    doc = manifest()
    if args.json:
        print(json.dumps(doc, indent=1, sort_keys=True))
    else:
        for tool in doc["tools"]:
            print(f"{tool['name']:<22} {tool['description']}")
    return 0


def add_parsers(words: argparse._SubParsersAction) -> None:
    t = words.add_parser("tools", help="the agent tool manifest (MCP style)")
    t.add_argument("--json", action="store_true")
    t.set_defaults(handler=_tools)
    m = words.add_parser("mcp", help="serve the agent tools over stdio (MCP tools/list and tools/call)")
    m.set_defaults(handler=lambda args: serve())

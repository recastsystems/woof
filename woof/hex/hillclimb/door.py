# SPDX-License-Identifier: Apache-2.0
"""The ``woof hex hillclimb`` door: one parser, its words registered by the module that owns them.

Each row of :data:`WORDS` is a module of this package and the function in it that adds that module's words to the
``hillclimb`` sub-parser (``add_parsers(words)``, where ``words`` is the ``argparse`` sub-parsers action).  A word's
handler is set with ``set_defaults(handler=...)`` and returns the process exit code, as every other door's does.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util

#: (module, adder): the order is the order ``woof hex hillclimb --help`` lists the words in.
WORDS: tuple[tuple[str, str], ...] = (
    ("woof.hex.hillclimb.options", "add_parsers"),   # options, schema
    ("woof.hex.hillclimb.recipe", "add_parsers"),    # validate, hash
    ("woof.hex.hillclimb.bench", "add_parsers"),     # bench, verify
    ("woof.hex.hillclimb.edit", "add_parsers"),      # edit
    ("woof.hex.hillclimb.climb", "add_parsers"),     # propose, run, score, grad, status
    ("woof.hex.hillclimb.compare", "add_parsers"),
    ("woof.hex.hillclimb.maps", "add_parsers"),
    ("woof.hex.hillclimb.trials", "add_parsers"),
    ("woof.hex.hillclimb.screen", "add_parsers"),
    ("woof.hex.hillclimb.batch", "add_parsers"),
    ("woof.hex.hillclimb.moves", "add_parsers"),
    ("woof.hex.hillclimb.train", "add_parsers"),
    ("woof.hex.hillclimb.fast", "add_parsers"),
    ("woof.hex.hillclimb.tools", "add_parsers"),     # tools, mcp
    ("woof.hex.hillclimb.investigate", "add_parsers"),   # investigate (plan, approve, run, report, propose)
)


def add_hillclimb_parser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "hillclimb",
        help="EXPERIMENTAL: a gfs_v17 60 km benchmark an AI agent climbs (options, recipes, runs, scores, gradients)",
        description=__doc__.splitlines()[0] if __doc__ else None,
    )
    words = parser.add_subparsers(dest="hillclimb_word", required=True)
    for module, adder in WORDS:
        # THE BREAKAGE THIS PREVENTS: the three hill-climb modules (options and climb; bench and verify; edit) are
        # built on three branches that land one at a time; a row naming a module its branch does not carry yet
        # would stop every hillclimb word with ModuleNotFoundError.  At the fold every row's module is present
        # (tests/test_hillclimb_door.py holds the merged tree to that).
        if importlib.util.find_spec(module) is None:
            continue
        getattr(importlib.import_module(module), adder)(words)

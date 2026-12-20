"""Regenerate the command index with PYTHONPATH=src python tools/build_cli_options_doc.py."""

import argparse
from pathlib import Path

from woof.hex.cli import build_parser


def sections(parser, name):
    options = sorted(key for key in parser._option_string_actions if key not in ("--help", "-h"))
    if options:
        yield f"## `{name}`"
        yield ""
        for start in range(0, len(options), 5):
            yield " ".join(f"`{key}`" for key in options[start:start + 5])
        yield ""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for word, child in sorted(action.choices.items()):
                yield from sections(child, f"{name} {word}")


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs" / "cli-options.md"
    path.write_text("\n".join([
        "# Command options",
        "",
        "Use the command name followed by `--help` for arguments, choices and examples.",
        "This index lists parser spellings, including compatibility flags. Some combinations require",
        "a specific source or mesh. See [zoom ensembles](zoom-ensemble.md) and [zoom rosters](zoom-roster.md).",
        "",
        *sections(build_parser(), "woof hex"),
    ]), encoding="utf-8")

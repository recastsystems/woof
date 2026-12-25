"""Regenerate docs/cli-options.md from the commands' own help: PYTHONPATH=src python tools/build_cli_options_doc.py.

``--print`` writes the page to standard output instead. The words, the common options and the developers' options are
rows of ``woof.hex.option_help``."""

import sys
from pathlib import Path

from woof.hex.cli import build_parser
from woof.hex.option_help import commands, one_line, page_section

HEAD = """# Command options

Every option of every command, with what it does and its default. `woof hex COMMAND --help` says more on each;
`global`, `regional` and `forecast` print their everyday options there and every option with `--help-all`. The options
most runs need come first in each command, those for work on hex itself last.

`regional`, `global`, `run-plan`, `country`, `mesh-plan`, `moving run`, `cycle`, `ensemble` and `s2s` also take the
forecast's own options as written there (`--physics-suite hrrrv5`, `--dt 15`): see [`forecast`](#woof-hex-forecast).

A command also reads the word another command uses for the same thing: the folder it writes (`--work-dir`, `--out-dir`,
`--casedir`, `--out`, `--output`), the place (`--point LAT,LON`, `--at LAT,LON`, `--lat` with `--lon`, `--center-lat`
with `--center-lon`) and the grid spacing (`--fine-dx-m` in metres; `--fine-km`, `--dx-km` and `--resolution-km` in
kilometres). The word in the command's own table is the one its `--help` prints.

`regional --roster ROSTER.json` takes its starts, lengths and edges from a member list: see
[the members of one region from a roster](regional-roster.md).
"""


def page() -> str:
    rows = [(name, parser, line or parser.description or "") for name, parser, line in commands(build_parser())]
    out = [HEAD, "| Command | What it does |", "|---|---|"]
    for name, parser, line in rows:
        if name and " " not in name:
            # No code font: a backticked option in this list would read as one of the command's own.
            out.append(f"| [woof hex {name}](#woof-hex-{name}) | {one_line(line, 160).replace('|', chr(92) + '|')} |"
                       if page_section(name, parser, line) else
                       f"| woof hex {name} | {one_line(line, 160).replace('|', chr(92) + '|')} |")
    out.append("")
    for name, parser, line in rows:
        out += page_section(name, parser, line)
    return "\n".join(out).rstrip("\n") + "\n"


if __name__ == "__main__":
    if "--print" in sys.argv[1:]:
        sys.stdout.write(page())
    else:
        path = Path(__file__).resolve().parents[1] / "docs" / "cli-options.md"
        path.write_text(page(), encoding="utf-8")

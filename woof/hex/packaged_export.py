"""woof's source-intermediate command with the published snow depth, and GFS's snow water doubled, in the first guess.

woof decodes the snow depth of every packaged source that has one (RRFS and its ensemble, ICON, GEM HRDPS), and its table
of exported fields (wps-intermediate-fields.v1.json) has no row for it, so a start never saw it. This runs the same
command with that table and two rows more, SNOD and the sea-ice thickness ICETK. A woof whose table has them is run as
it is.

The command writes NCEP's global snow water as published, half of what WPS and a plain GFS start have. Where a source reads
or borrows that water (HAFS, GFS with a storm merge, the AI models on GFS's land), it is doubled in the file just written,
and woof's receipt gets the new checksum and a ``gfs_snow_water`` entry (snow_depth.double_exported).

    python -m woof.hex.packaged_export --source rrfs --fetch-dir DIR ...     (the arguments of woof source-intermediate)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from .snow_depth import double_exported

SNOW_DEPTH = {"field": "snow_depth", "wps": "SNOD", "units": "m", "axis": "surface", "absent": "skip"}
ICE_THICKNESS = {"field": "sea_ice_thickness", "wps": "ICETK", "units": "m", "axis": "surface", "absent": "skip"}


def table_with_depth(table: Path, folder: Path) -> Path:
    """The field table itself when it exports SNOD and ICETK, else a copy in ``folder`` with the rows it lacks."""
    document = json.loads(Path(table).read_text(encoding="utf-8"))
    held = {row.get("wps") for row in document["bindings"]}
    lacking = [row for row in (SNOW_DEPTH, ICE_THICKNESS) if row["wps"] not in held]
    if not lacking:
        return Path(table)
    document["bindings"].extend(lacking)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / Path(table).name
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return out


def settle_snow(command, printed: str) -> str:
    """The engine's printed receipt of a first guess, after GFS's snow water in that file is doubled."""
    given = lambda word: Path(command[command.index(word) + 1])
    # A storm merge or a vortex step writes its frames beside the composed ones, whose record names the lenders.
    done = double_exported(given("--out"), given("--frameset").parent / "composed")
    if done is None:
        return printed
    lines = printed.splitlines()
    receipt = json.loads(lines[-1])
    receipt["gfs_snow_water"] = done
    receipt["output"]["sha256"] = hashlib.sha256(given("--out").read_bytes()).hexdigest()
    return "\n".join([*lines[:-1], json.dumps(receipt)]) + "\n"


class _Subprocess:
    """The subprocess module, whose ``run`` gives an engine command that names a field table the one with the depth, and
    settles the snow of the file it wrote."""

    def __init__(self, module, folder: Path):
        self._module, self._folder = module, folder

    def __getattr__(self, name):
        return getattr(self._module, name)

    def run(self, command, *args, **kwargs):
        if not isinstance(command, list) or "--contract" not in command:
            return self._module.run(command, *args, **kwargs)
        at = command.index("--contract") + 1
        command[at] = str(table_with_depth(command[at], self._folder))      # in place: woof's receipt quotes it
        done = self._module.run(command, *args, **kwargs)
        if done.returncode == 0 and "--frameset" in command:
            done.stdout = settle_snow(command, done.stdout)
        return done


def main(argv: list[str]) -> int:
    from woof import cli, source_intermediate
    folder = Path(argv[argv.index("--work-dir") + 1]) if "--work-dir" in argv else Path.cwd()
    source_intermediate.subprocess = _Subprocess(source_intermediate.subprocess, folder)
    return int(cli.main(["source-intermediate", *argv]) or 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

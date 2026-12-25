"""Hold two lists of this tree against the Rust sources they repeat; run by the recipes on the source they build.

    python3 tools/engine_lists.py SOURCE

- woof.hex.mpas_names.NAMES, the second names a history carries, against the converter's SECOND_NAMES: a pair missing
  there is kept twice in every store.
- woof.hex.store_columns.COLUMN_FIELDS against rw-columns' own list: a field missing there is asked of a program that does
  not write it.
"""
import ast
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CRATES = Path("tools/rustwx/crates")


def python_value(module: str, name: str):
    """The literal ``name`` of src/hexcore/``module``, without importing the package (the build image has no NumPy)."""
    for node in ast.parse((ROOT / "src/hexcore" / module).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == [name]:
            return ast.literal_eval(node.value)
    raise SystemExit(f"src/hexcore/{module} has no {name}")


def rust_list(source: Path, file: str, name: str) -> str:
    text = (source / CRATES / file).read_text(encoding="utf-8")
    found = re.search(rf"const {name}: &\[.*?\] = &\[(.*?)\];", text, re.S)
    if not found:
        raise SystemExit(f"{file} has no {name}")
    return found.group(1)


def differences(source: Path) -> list[str]:
    pairs = re.findall(r'\("(\w+)", "(\w+)"\)', rust_list(source, "rw-mpas/src/history.rs", "SECOND_NAMES"))
    ours = {(new, old) for old, new in python_value("mpas_names.py", "NAMES").items()}
    columns = tuple(re.findall(r'"(\w+)"', rust_list(source, "rw-columns/src/lib.rs", "COLUMN_FIELDS")))
    said = [f"{new} and {old} are one field in {where} only" for where, only in
            (("hexcore.mpas_names", ours - set(pairs)), ("rw-mpas SECOND_NAMES", set(pairs) - ours))
            for new, old in sorted(only)]
    if columns != python_value("store_columns.py", "COLUMN_FIELDS"):
        said.append(f"woof.hex.store_columns.COLUMN_FIELDS is not rw-columns' list: {', '.join(columns)}")
    return said


if __name__ == "__main__":
    if said := differences(Path(sys.argv[1])):
        raise SystemExit("\n".join(said))

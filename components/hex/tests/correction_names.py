"""The correction names a run is expected to apply, read from the entries themselves.

An entry states the slots and schemes it lives in, so a test asks for "every fix of the schemes this run uses" and a new
entry needs no list to be edited.  The entries that also depend on an option are named here with it.
"""
import ast
import inspect

from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842
from woof.hex.mpasphys.rrfs.driver_rrfs import specification
from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS

#: Entries of the MPAS suites that wait for an option: leave-one-out is still by name.
BY_OPTION = {
    "RP4": lambda options: options.get("config_mynn_tkeadvect", False),
    "RP6": lambda options: options.get("config_pbl_interval", "none") != "none",
    "RP8": lambda options: int(options.get("config_mynn_mixlength", 2)) == 1,
    "RP16": lambda options: bool(options.get("config_microp_re", False)),
    "RP17": lambda options: bool(options.get("config_microp_re", False)),
}


def suite_fixes(config) -> set[str]:
    """Every entry of the MPAS suites that lives in a scheme this run uses."""
    return {name for name, row in CORRECTIONS_V842.items()
            if BY_OPTION.get(name, lambda options: True)(config.options)
            and any(config.active(slot) and (schemes is None or config.selectors[slot] in schemes)
                    for slot, schemes in row["slots"].items())}


def _runs_from(config, slot, modules) -> bool:
    """Whether this run's table takes the slot's scheme from one of ``modules`` (None: any)."""
    entry = (specification(config)["slots"][slot].get("cuda_entries") or {}).get(config.selectors.get(slot)) or {}
    return modules is None or entry.get("module") in modules


def fork_fixes(config, *, slot=None) -> set[str]:
    """Every entry of the RRFS fork that lives in a scheme this run uses (one slot's alone with ``slot``)."""
    return {name for name, row in FORK_CORRECTIONS.items()
            if slot in (None, row["slot"]) and config.selectors.get(row["slot"]) in row["schemes"]
            and all(config.selectors.get(other) in schemes for other, schemes in row.get("needs", {}).items())
            and _runs_from(config, row["slot"], row.get("modules"))
            and config.selectors.get("microphysics") in row.get("microphysics", (config.selectors.get("microphysics"),))}


def written_names(module, table: str) -> list[str]:
    """The names as the source writes them: a dict keeps the last of two equal keys and says nothing."""
    dicts = {}
    for node in ast.parse(inspect.getsource(module)).body:
        target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0] if isinstance(node, ast.Assign) else None
        value = getattr(node, "value", None)
        value = value.args[0] if isinstance(value, ast.Call) and value.args else value
        if isinstance(target, ast.Name) and isinstance(value, ast.Dict):
            dicts[target.id] = value
    if table not in dicts:
        raise AssertionError(f"{module.__name__} has no {table}")

    def names(row):
        for key, value in zip(row.keys, row.values):
            if key is None:                             # **another table of the module
                yield from names(dicts[value.id])
            else:
                yield key.value
    return list(names(dicts[table]))


def repeated(names) -> list[str]:
    names = list(names)
    return sorted({name for name in names if names.count(name) > 1})

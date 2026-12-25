"""The engine's sounding writer reads its history files under the products' one netCDF lock.

THE BREAKAGE THIS PREVENTS (0.7.15 freeze recordings on gpuwm 3.0.20, 21 Dec 2026): gpuwm 3.0.20's
``soundings.inventory`` opens every history file with netCDF4 in the calling process, and the products door writes each
view's column store from its own thread; two views of a global run opened netCDF at once and the process died in HDF5
(segmentation fault in libhdf5) at its products.  woof.hex.netcdf_lock.engine_soundings wraps the engine's ``inventory``
in ``NETCDF``, and every hex caller of the engine's soundings goes through it."""
from __future__ import annotations

import ast
from pathlib import Path
import threading
from types import ModuleType

import woof.hex
from woof.hex.netcdf_lock import NETCDF, engine_soundings

ROOT = Path(woof.hex.__file__).resolve().parent


def _held_elsewhere() -> bool:
    """Whether another thread holds NETCDF now (asked from a thread of its own)."""
    seen = []

    def ask():
        got = NETCDF.acquire(blocking=False)
        if got:
            NETCDF.release()
        seen.append(got)

    thread = threading.Thread(target=ask)
    thread.start()
    thread.join()
    return not seen[0]


def _stand_in():
    module = ModuleType("woof.soundings")
    held = []

    def inventory(run, *, domain=None):
        held.append(_held_elsewhere())
        return [{"path": str(run)}]

    def write_columns(run, out, **kwargs):   # the engine looks its inventory up at call time, as woof's does
        return module.inventory(Path(run), domain=kwargs.get("domain"))

    module.inventory, module.write_columns = inventory, write_columns
    return module, held


def test_the_engine_inventory_runs_under_the_lock_and_is_wrapped_once():
    module, held = _stand_in()
    original = module.inventory
    guarded = engine_soundings(module)
    assert guarded.write_columns("run", "out") == [{"path": "run"}]
    assert held == [True]
    assert not _held_elsewhere()                 # let go once the walk returns
    engine_soundings(module)
    assert module.inventory.__wrapped__ is original


def test_every_hex_caller_of_the_engine_soundings_goes_through_the_lock():
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "woof.soundings":
                assert [alias.name for alias in node.names] == ["point"], (path.name, node.lineno)
            if isinstance(node, ast.ImportFrom) and node.module == "woof":
                assert "soundings" not in [alias.name for alias in node.names], (path.name, node.lineno)
            if isinstance(node, ast.Import):
                assert "woof.soundings" not in [alias.name for alias in node.names], (path.name, node.lineno)

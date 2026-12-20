"""Every CuPy module path woof imports a name from exists in the installed CuPy.

THE BREAKAGE THIS PREVENTS: an import that runs only on an error path fails there and hides the error it was to
raise. ``woof.core.cu99_launch`` imported ``CUDADriverError`` from ``cupy.cuda.driver``, which CuPy binds as an
attribute of ``cupy.cuda`` (the module is ``cupy_backends.cuda.api.driver``), not as an importable module, on CuPy
14.2 and 14.3 alike; a failed CU99 launch therefore reported "No module named 'cupy.cuda.driver'" instead of the
driver's error. An import inside a ``try`` that catches the import failure is a version branch and is not checked.
"""
from __future__ import annotations

import ast
import ctypes
import importlib
from pathlib import Path
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
_CUPY_ROOTS = {"cupy", "cupyx", "cupy_backends"}
_CATCHES = {"ImportError", "ModuleNotFoundError", "AttributeError", "Exception", "BaseException"}


def _catches_import_failure(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(kind, ast.Name) and kind.id in _CATCHES for kind in kinds)


def _unguarded_cupy_imports():
    for path in sorted((ROOT / "woof").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        guarded = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and any(map(_catches_import_failure, node.handlers)):
                for statement in node.body:
                    guarded.update(id(inner) for inner in ast.walk(statement))
        for node in ast.walk(tree):
            if id(node) in guarded:
                continue
            if (isinstance(node, ast.ImportFrom) and not node.level and node.module
                    and node.module.split(".")[0] in _CUPY_ROOTS):
                yield path, node.lineno, node.module, [alias.name for alias in node.names]
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _CUPY_ROOTS:
                        yield path, node.lineno, alias.name, []


def test_every_unguarded_cupy_import_path_resolves():
    pytest.importorskip("cupy")
    missing = []
    for path, line, module, names in _unguarded_cupy_imports():
        site = f"{path.relative_to(ROOT).as_posix()}:{line}"
        try:
            imported = importlib.import_module(module)
        except ImportError as exc:
            missing.append(f"{site}: {module} ({exc})")
            continue
        for name in names:
            if name == "*" or hasattr(imported, name):
                continue
            try:
                importlib.import_module(f"{module}.{name}")
            except ImportError:
                missing.append(f"{site}: {module}.{name}")
    assert not missing, "CuPy import paths the installed CuPy does not have:\n" + "\n".join(missing)


def test_a_failed_cu99_launch_raises_the_driver_error(monkeypatch):
    driver = pytest.importorskip("cupy_backends.cuda.api.driver")
    from woof.core import cu99_launch

    class Library:
        def gpuwm_cu99_launch_tiles(self, *arguments):
            return 700  # CUDA_ERROR_ILLEGAL_ADDRESS, as the Rust launcher returns a driver status

    monkeypatch.setattr(cu99_launch, "load", lambda: Library())
    monkeypatch.setattr(cu99_launch, "_cuda_driver",
                        lambda: types.SimpleNamespace(cuLaunchKernel=ctypes.c_void_p(0)))
    pointer = types.SimpleNamespace(ptr=0)
    arrays = [types.SimpleNamespace(data=pointer)] * 28
    with pytest.raises(driver.CUDADriverError, match="CUDA_ERROR_ILLEGAL_ADDRESS"):
        cu99_launch.launch_tiles(pointer, arrays, (0.0,) * 3, (0,) * 10, tile=1, stream=pointer)

# SPDX-License-Identifier: Apache-2.0
"""The engines the PyTorch front can drive: engine name -> adapter.

An adapter is the few callables the front needs from an engine.  The front
itself knows nothing of any engine; each engine that has a native adjoint
gives one adapter, and the same ``EngineModel`` then drives it.

    from woof.ad.torch.registry import EngineAdapter, register
    register("my-engine", "my_package.ad.torch_adapter:adapter")   # or a callable

or, from another package, without importing woof at install time, an entry
point in ``pyproject.toml``:

    [project.entry-points."woof.ad.torch_engines"]
    my-engine = "my_package.ad.torch_adapter:adapter"

The value names an :class:`EngineAdapter` or a callable that returns one; it
is imported only when the engine is first asked for.  This module imports
neither PyTorch nor CuPy.
"""
from __future__ import annotations

import dataclasses
from importlib import import_module
from typing import Any, Callable

__all__ = ["ENTRY_POINT_GROUP", "EngineAdapter", "register", "get", "names", "UnknownEngine"]

ENTRY_POINT_GROUP = "woof.ad.torch_engines"


class UnknownEngine(KeyError):
    pass


@dataclasses.dataclass(frozen=True)
class EngineAdapter:
    """What the PyTorch front needs from one engine.

    name        the engine's name in the table
    fields      the prognostic fields a tensor may carry, in order
    prepare()   called once per process before the engine's first step
                (attaches the adjoint recorder); may raise if it is too late
    check(state, cfg)
                raises, naming the option, when the configuration or the state
                is outside what the adjoint supports
    copy_state(state) -> state
                an independent copy of the whole model state
    get_field(state, name) -> CuPy array
                the field as the engine holds it (a view, not a copy)
    put_field(state, name, values)
                write a CuPy array's values into the field (cast to its type)
    advance(state, cfg, steps) -> state
                the engine's own steps, nothing recorded
    gradient(state, cfg, steps, seeds, slots) -> {field: CuPy float64 array}
                dJ/dx at the window start for J = sum_f <seeds[f], x_f(end)>,
                by the native adjoint; ``slots`` (int or None) is the number
                of stored states of the checkpoint schedule
    build_case(name) -> (state, cfg)
                optional: a built-in case, ready to step (calls prepare first)
    cases       names build_case accepts
    precision   the engine's forward floating type ("float32", "float64")
    note        one line on what the adjoint covers
    fd_fields   optional: the fields the front's own finite-difference check perturbs by
                default (``woof.ad.torch.check.front_extras``); empty means every input
    adjoint_precision
                the floating type the native adjoint works in ("float64", or "float32" for an
                adjoint whose derivative kernels run in float32, as ArWen Global's do): the check's
                linearity tolerance follows it
    """

    name: str
    fields: tuple
    prepare: Callable[[], Any]
    check: Callable[[Any, Any], None]
    copy_state: Callable[[Any], Any]
    get_field: Callable[[Any, str], Any]
    put_field: Callable[[Any, str, Any], None]
    advance: Callable[[Any, Any, int], Any]
    gradient: Callable[..., dict]
    build_case: Callable[[str], tuple] | None = None
    cases: tuple = ()
    precision: str = "float32"
    note: str = ""
    fd_fields: tuple = ()
    adjoint_precision: str = "float64"


#: Engines that ship with woof.
_BUILTIN = {"arwen-regional": "woof.ad.torch.engines:arwen_regional"}
_REGISTERED: dict[str, Any] = {}
_RESOLVED: dict[str, EngineAdapter] = {}


def register(name: str, adapter, *, replace: bool = False) -> None:
    """Add an engine: ``adapter`` is an EngineAdapter, a callable returning one,
    or a ``"module:attribute"`` string naming either (imported on first use)."""
    if not isinstance(name, str) or not name:
        raise ValueError("an engine name is a non-empty string")
    if not replace and (name in _REGISTERED or name in _BUILTIN):
        raise ValueError(f"engine {name!r} is already registered (pass replace=True to replace it)")
    _REGISTERED[name] = adapter
    _RESOLVED.pop(name, None)


def _entry_points() -> dict:
    try:
        from importlib.metadata import entry_points
        return {ep.name: ep for ep in entry_points(group=ENTRY_POINT_GROUP)}
    except Exception:   # pragma: no cover - a broken distribution must not hide the built-in engines
        return {}


def names() -> tuple:
    """Every engine name the table can resolve: built in, registered, entry points."""
    return tuple(dict.fromkeys([*_BUILTIN, *_REGISTERED, *_entry_points()]))


def _resolve(spec):
    if isinstance(spec, str):
        mod, sep, attr = spec.partition(":")
        if not sep or not mod or not attr:
            raise ValueError(f"an engine adapter is named 'module:attribute', not {spec!r}")
        spec = getattr(import_module(mod), attr)
    elif hasattr(spec, "load") and hasattr(spec, "group"):     # an entry point
        spec = spec.load()
    if isinstance(spec, EngineAdapter):
        return spec
    if callable(spec):
        out = spec()
        if isinstance(out, EngineAdapter):
            return out
    raise TypeError(f"{spec!r} is not an EngineAdapter or a callable that returns one")


def get(name: str) -> EngineAdapter:
    """The adapter of engine ``name`` (imported on first use)."""
    if name in _RESOLVED:
        return _RESOLVED[name]
    if name in _REGISTERED:
        spec = _REGISTERED[name]
    elif name in _BUILTIN:
        spec = _BUILTIN[name]
    else:
        eps = _entry_points()
        if name not in eps:
            raise UnknownEngine(f"no engine {name!r} for the PyTorch front (known: {', '.join(names())})")
        spec = eps[name]
    adapter = _resolve(spec)
    if adapter.name != name:
        adapter = dataclasses.replace(adapter, name=name)
    _RESOLVED[name] = adapter
    return adapter

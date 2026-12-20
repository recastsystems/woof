"""CuPy's compiler identity and its cached-compile arguments, read one way on every CuPy release.

THE BREAKAGE (CuPy 14.3.0, PyPI 17 Dec 2026).  CuPy removed the private ``cupy.cuda.compiler._get_cupy_cache_key``.
Every reader of the compiler identity called it unguarded: the kernel prewarm manifest (:mod:`woof.hex.kernel_prewarm`),
the prebuilt kernel pack and warm store (:func:`woof.hex.cuda_backend.aot.compiler_identity`) and the kernel plan
(:func:`woof.hex.kernel_plan.compiler_identity`).  On 14.3 each raised AttributeError, and ``woof hex doctor`` showed
the error on an INFO line and printed "Every check passed".  woof hex 0.7.11 held CuPy below 14.3 in its GPU extras;
this module is the fix, and every reader takes the identity from it.

WHAT 14.3 HAS INSTEAD.  The removed function returned ``cupy._core.core.CUPY_CACHE_KEY``, one checksum of CuPy's
bundled headers.  14.3 keys each disk-cache entry with checksums of only the header groups that entry's source
includes (``cupy._core._header_cache_keys``, which ``cupy.cuda.compiler`` imports as ``_header_cache_keys``);
``HEADER_CACHE_KEYS["keys"]["full"]`` checksums every bundled header, the coverage the old key had.  The same release
dropped ``extra_source`` from ``_compile_with_cache_cuda`` and added the keyword-only ``use_bundled_headers`` and
``use_toolkit_headers``, so a call bound by 14.2's positional order names every argument after ``arch`` wrongly
(:func:`bind_cached_compile`).  And ``cupy._core.core.assemble_cupy_compiler_options`` no longer returns CuPy's
include directories (:func:`cupy_include_options`).

THE KEY (:func:`cache_key`).  CuPy's own key where the loaded release has one, unchanged, so identities, packs,
plans and manifests recorded under CuPy 14.2 or earlier still match.  Otherwise a derived key,
``derived-v1:<40 hex>``, the sha256 of: ``cupy.__version__``; the NVRTC version; the sha256 of CuPy's compiler module
(``cupy/cuda/compiler.py``, which holds CuPy's cache-key form and the options it appends to every compile); the
full bundled-header checksum when CuPy publishes one; and the CuPy settings that change what it compiles
(``CUPY_COMPILE_WITH_PTX``, ``CUPY_NVRTC_USE_PCH``, ``CUPY_CUDA_COMPILE_WITH_DEBUG``, read as CuPy reads them).  The
``CUPY_CACHE_*`` settings (``CUPY_CACHE_DIR``, ``CUPY_CACHE_IN_MEMORY``, ``CUPY_CACHE_SAVE_CUDA_SOURCE``) move or
skip the disk cache and change no image, so they stay out: a member-local ``CUPY_CACHE_DIR`` must still find the
box's manifests and plans.  The key is the same in every process of one install and changes when CuPy, its headers,
its compiler module, NVRTC or one of those settings changes.

PRIVATE NAMES (:data:`PRIVATE_NAMES`, :func:`census`).  hexcore reads fifteen private ``cupy.cuda.compiler``
names (``_compile_module_with_cache`` only here, when a wrapper hides the cached entry's signature).  CuPy 14.3.0
still has fourteen; ``_get_cupy_cache_key`` is gone.  Of the fourteen, ``_compile_with_cache_cuda`` changed its
parameters (above), ``_compile_module_with_cache`` gained the same two header flags, and ``_hash_hexdigest`` now
also takes several parts; one bytes argument, the form hexcore passes, hashes as before.  ``_header_cache_keys``
exists only from 14.3 and is read only when present.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import threading
from typing import Any

#: Every private ``cupy.cuda.compiler`` name hexcore reads (``grep -rhoE "compiler\._\w+" src/hexcore``).
PRIVATE_NAMES = (
    "_cache_payload_version",
    "_compile_module_with_cache",
    "_compile_using_nvrtc_no_warning",
    "_compile_with_cache_cuda",
    "_empty_file_preprocess_cache",
    "_get_arch",
    "_get_arch_for_options_for_nvrtc",
    "_get_bool_env_variable",
    "_get_cupy_cache_key",
    "_get_nvrtc_version",
    "_hash_hexdigest",
    "_preprocess",
    "_set_kernel_cache_backend",
    "_use_pch",
    "_use_ptx",
)

#: ``_compile_with_cache_cuda``'s positional parameters through CuPy 14.2.
CACHED_COMPILE_FIELDS_14_2 = ("source", "options", "arch", "extra_source", "backend",
                              "enable_cooperative_groups", "name_expressions", "log_stream",
                              "cache_in_memory", "jitify", "to_ltoir")
#: Keyword-only flags CuPy 14.3 added to ``_compile_with_cache_cuda``; recorded only when set.
CACHED_COMPILE_FLAGS = ("use_bundled_headers", "use_toolkit_headers")

DERIVED_PREFIX = "derived-v1:"
#: CuPy settings that change what it compiles.  The CUPY_CACHE_* settings change where images live, not what they are.
COMPILE_SETTINGS = ("CUPY_COMPILE_WITH_PTX", "CUPY_NVRTC_USE_PCH", "CUPY_CUDA_COMPILE_WITH_DEBUG")

_lock = threading.Lock()
_module_digests: dict[tuple[str, int, int], str] = {}
_fields_memo: dict[int, tuple[Any, tuple[str, ...]]] = {}


def _compiler():
    from cupy.cuda import compiler

    return compiler


def _cupy_version() -> str:
    import cupy

    return str(cupy.__version__)


def census(compiler=None) -> dict[str, list[str]]:
    """Which of :data:`PRIVATE_NAMES` the loaded CuPy has."""
    compiler = _compiler() if compiler is None else compiler
    present = [name for name in PRIVATE_NAMES if hasattr(compiler, name)]
    return {"present": present, "missing": [name for name in PRIVATE_NAMES if name not in present]}


def nvrtc_version(compiler=None) -> tuple[int, ...]:
    """The loaded NVRTC's (major, minor): CuPy's memoized reader, else NVRTC's own ``getVersion``."""
    compiler = _compiler() if compiler is None else compiler
    reader = getattr(compiler, "_get_nvrtc_version", None)
    if callable(reader):
        return tuple(int(part) for part in reader())
    from cupy_backends.cuda.libs import nvrtc

    return tuple(int(part) for part in nvrtc.getVersion())


def cupy_own_cache_key(compiler=None) -> str | None:
    """CuPy's install-wide cache key (CuPy 14.2 and earlier), or None on a release that has none."""
    compiler = _compiler() if compiler is None else compiler
    reader = getattr(compiler, "_get_cupy_cache_key", None)
    return str(reader()) if callable(reader) else None


def _flag(name: str) -> bool:
    # cupy.cuda.compiler._get_bool_env_variable's rule, so unset, "" and "0" are one setting.
    value = os.environ.get(name)
    if not value:
        return False
    try:
        return int(value) == 1
    except ValueError:
        return False


def _module_digest(compiler) -> str | None:
    path = getattr(compiler, "__file__", None)
    if not path:
        return None
    try:
        stat = os.stat(path)
        memo = (str(path), stat.st_size, stat.st_mtime_ns)
        with _lock:
            known = _module_digests.get(memo)
        if known is None:
            with open(path, "rb") as stream:
                known = hashlib.sha256(stream.read()).hexdigest()
            with _lock:
                _module_digests[memo] = known
        return known
    except OSError:
        return None


def _bundled_header_key(compiler) -> str | None:
    keys = getattr(getattr(compiler, "_header_cache_keys", None), "HEADER_CACHE_KEYS", None)
    try:
        return str(keys["keys"]["full"])
    except (KeyError, TypeError):
        return None


def derived_parts(compiler=None) -> dict[str, Any]:
    """What the derived key is a digest of (no private CuPy name is required)."""
    compiler = _compiler() if compiler is None else compiler
    return {"cupy": _cupy_version(), "nvrtc": list(nvrtc_version(compiler)),
            "compiler_module_sha256": _module_digest(compiler),
            "bundled_headers": _bundled_header_key(compiler),
            "settings": {name: _flag(name) for name in COMPILE_SETTINGS}}


def derived_cache_key(compiler=None) -> str:
    parts = derived_parts(compiler)
    return DERIVED_PREFIX + hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()[:40]


def cache_key(compiler=None) -> str:
    """The compiler's cache key: CuPy's own where it has one, else :func:`derived_cache_key`.

    Raises only when the compiler itself cannot be read (no CuPy, no loadable NVRTC).
    """
    compiler = _compiler() if compiler is None else compiler
    own = cupy_own_cache_key(compiler)
    return own if own is not None else derived_cache_key(compiler)


def cupy_include_options(core=None) -> tuple[str, ...]:
    """The ``-I`` options CuPy gives its own compiles: its bundled headers, then the CUDA runtime headers.

    Through CuPy 14.2 ``cupy._core.core.assemble_cupy_compiler_options(())`` returned them beside ``--std``.  14.3
    returns only ``--std=c++17`` there and adds the directories itself with ``add_cupy_include_dirs`` and
    ``add_runtime_include_dirs``: the same five directories in the same order (cupy-cuda12x 14.2.0 and 14.3.0 read
    side by side on one host, 18 Dec 2026).  Without this, a raw NVRTC unit that takes CuPy's headers (the RRFS smoke
    column graph's ``cuda/barrier``) found none on 14.3.
    """
    if core is None:
        from cupy._core import core
    includes = tuple(str(option) for option in core.assemble_cupy_compiler_options(()) if str(option).startswith("-I"))
    if includes:
        return includes
    added: tuple = ()
    for name in ("add_cupy_include_dirs", "add_runtime_include_dirs"):
        helper = getattr(core, name, None)
        if callable(helper):
            added += tuple(helper(()))
    return tuple(str(option) for option in added if str(option).startswith("-I"))


def cached_compile_fields(function=None, compiler=None) -> tuple[str, ...]:
    """The positional parameters of the loaded CuPy's ``_compile_with_cache_cuda``.

    Read through any wrapper that names what it wraps (``__wrapped__``).  A wrapper that hides the signature is
    resolved by ``_compile_module_with_cache``: a CuPy whose module entry takes ``extra_source`` keys by it.
    """
    if function is None:
        compiler = _compiler() if compiler is None else compiler
        function = getattr(compiler, "_compile_with_cache_cuda", None)
    with _lock:
        memo = _fields_memo.get(id(function))
    if memo is not None and memo[0] is function:
        return memo[1]
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        parameters = {}
    named = tuple(name for name, parameter in parameters.items()
                  if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD))
    if named[:3] != ("source", "options", "arch"):
        # Read again on every call: the answer comes from the compiler, not from this function.
        try:
            compiler = _compiler() if compiler is None else compiler
            entry = inspect.signature(compiler._compile_module_with_cache).parameters
        except (AttributeError, ImportError, TypeError, ValueError):
            entry = None
        if entry is not None and "source" in entry and "extra_source" not in entry:
            return tuple(name for name in CACHED_COMPILE_FIELDS_14_2 if name != "extra_source")
        return CACHED_COMPILE_FIELDS_14_2
    with _lock:
        if len(_fields_memo) >= 64:
            _fields_memo.clear()  # a process wraps the entry a handful of times; never grows without bound
        _fields_memo[id(function)] = (function, named)
    return named


def bind_cached_compile(function, args: tuple, kwargs: dict, compiler=None) -> dict[str, Any]:
    """Name a ``_compile_with_cache_cuda`` call's arguments by the loaded CuPy's own parameters."""
    bound = dict(zip(cached_compile_fields(function, compiler), args))
    bound.update(kwargs)
    return bound


def set_flags(bound: dict[str, Any]) -> dict[str, bool]:
    """The CuPy 14.3 keyword-only flags a call set; empty on CuPy 14.2, so 14.2 records are unchanged."""
    return {name: True for name in CACHED_COMPILE_FLAGS if bound.get(name)}


def cached_compile_call(entry: dict[str, Any], function=None, compiler=None) -> tuple[list[Any], dict[str, Any]]:
    """The positional arguments and keywords that repeat a recorded call on the loaded CuPy.

    On CuPy 14.2 this is the positional call the prewarm made before, argument for argument.  A row recorded
    under a CuPy that hashed ``extra_source`` cannot be repeated on one that has no such parameter (ValueError).
    """
    fields = cached_compile_fields(function, compiler)
    names = entry.get("name_expressions")
    values = {"source": entry["source"], "options": tuple(entry["options"]), "arch": entry["arch"],
              "extra_source": entry.get("extra_source"), "backend": entry.get("backend", "nvrtc"),
              "enable_cooperative_groups": bool(entry.get("enable_cooperative_groups", False)),
              "name_expressions": None if names is None else list(names), "log_stream": None,
              "cache_in_memory": False, "jitify": bool(entry.get("jitify", False)),
              "to_ltoir": bool(entry.get("to_ltoir", False))}
    if "extra_source" not in fields and values["extra_source"] is not None:
        raise ValueError("the row was recorded under a CuPy that keyed its cache by extra_source")
    args = []
    for name in fields:
        if name not in values:
            break
        args.append(values[name])
    return args, set_flags(entry)


__all__ = ["CACHED_COMPILE_FIELDS_14_2", "CACHED_COMPILE_FLAGS", "COMPILE_SETTINGS", "DERIVED_PREFIX", "PRIVATE_NAMES",
           "bind_cached_compile", "cache_key", "cached_compile_call", "cached_compile_fields", "census",
           "cupy_include_options", "cupy_own_cache_key", "derived_cache_key", "derived_parts", "nvrtc_version",
           "set_flags"]

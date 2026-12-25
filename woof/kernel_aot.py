"""Source-bound cu12/cu13 kernel packs, using the common hex pack contract.

Only CUDA driver orchestration lives here. Cache misses keep the ordinary compiler.
"""
from __future__ import annotations

from woof.backend import compilation_target as _compilation_target

from contextlib import contextmanager
import hashlib
import inspect
import json
import lzma
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

def _default_pack_path() -> Path:
    try:
        from gpuwm_kernels import data_path
    except ModuleNotFoundError as error:
        if error.name != "gpuwm_kernels":
            raise
        # Source checkout; installed distributions require the matching companion.
        root = Path(__file__).resolve().parents[1]
        return root / "gpuwm-kernels" / "gpuwm_kernels" / "data" / "kernel-pack.json"
    return data_path() / "kernel-pack.json"

DEFAULT_PACK = _default_pack_path()
#: Ada (sm_89: RTX 4090, L40S), Hopper (sm_90: H100, H200), Blackwell
#: datacenter (sm_100: B200) and Blackwell RTX (sm_120: RTX 5090, RTX PRO 6000).
ARCHITECTURES = ("sm_89", "sm_90", "sm_100", "sm_120")
#: Turing (sm_75), Ampere datacenter (sm_80) and Ampere (sm_86).  The
#: kernels of the default first runs have a release file of their own for each of these cards and each compiler
#: (woof.kernel_images.card_bundle_path); no wheel and no other card's file holds them.  THE BREAKAGE THIS ENDS (3.0.19):
#: the packs held nothing for these cards, so a first forecast on one compiled every kernel after downloading the whole
#: pack made for the other cards.
OLDER_ARCHITECTURES = ("sm_75", "sm_80", "sm_86")
_BRIDGE_LOCK = threading.RLock()
_SITE_TOKEN = "@SITE@"
_PACKS: dict = {}
_PACK_DIGESTS: dict = {}
_PACK_DIGEST_LOCK = threading.Lock()
_PACK_RACY_SECONDS = 2.0
_WARNED: set = set()


def _version_tuple(path: Path, st):
    return (str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _version_match(path: Path, st) -> bool:
    try:
        return _version_tuple(path, path.stat()) == _version_tuple(path, st)
    except OSError:
        return False


def _pack_digest(path: Path, stat) -> str:
    """SHA-256 of a kernel pack file, memoized per process with same-tick/in-flight race guards."""
    key = _version_tuple(path, stat)
    with _PACK_DIGEST_LOCK:
        known = _PACK_DIGESTS.get(key)
    if known is not None:
        return known
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    changed = max(stat.st_mtime_ns, stat.st_ctime_ns)
    if time.time_ns() - changed >= _PACK_RACY_SECONDS * 1e9 and _version_match(path, stat):
        with _PACK_DIGEST_LOCK:
            _PACK_DIGESTS[key] = digest
    return digest


#: Compiler-bound unit families shipped beside the general pack as
#: ``kernel-packs/<family>-<compiler digest>.json.xz`` (tools/build_gfdleta_pack.py
#: --family). A scheme whose large unit would otherwise compile on one core
#: during the first forecast step is added here as data, not a new route:
#: gfdleta (ra_physics 99, a 377 s cold step) and mskf (cu_physics 11, a
#: 306 s cold step). firstrun (tools/build_firstrun_pack.py) holds what the front
#: doors' first runs request that an identity's other packs do not serve, for
#: the compiler each extra resolves fresh: PyTorch pins its own NVRTC, so
#: gpu-cu13,regional-torch and gpu-cu12,regional-torch-cu12 never get the general packs' compiler.
UNIT_PACK_FAMILIES = ("gfdleta", "mskf", "firstrun")


def unit_pack_path(family, identity):
    """A build-specific extension; never substitute a different compiler's image.

    Named by the compiler binding (woof.kernel_pack.binding: the NVRTC build, not the CuPy release), so CuPy
    14.2 and 14.3 installs of one NVRTC read the same file; its rows say which release's requests they serve."""
    if family not in UNIT_PACK_FAMILIES:
        raise ValueError(f"unknown kernel unit pack family {family!r}")
    from woof.kernel_pack import binding_digest
    return _companion_pack(family + "-" + binding_digest(identity) + ".json.xz")


def _companion_pack(filename):
    """``kernel-packs/<filename>`` in gpuwm-kernels, else in gpuwm-kernels-startup.

    The two companions split one set of compiler-bound files by size (each
    wheel stays under PyPI's 100 MB file limit); which one holds a file moves
    bytes only. Explicit/custom packs keep their own folder.
    """
    local = DEFAULT_PACK.parent / "kernel-packs" / filename
    if DEFAULT_PACK != _default_pack_path() or local.is_file():
        return local
    try:
        from gpuwm_kernels_startup import data_path
    except ModuleNotFoundError as error:
        if error.name != "gpuwm_kernels_startup":
            raise
        root = Path(__file__).resolve().parents[1]
        startup = root / "gpuwm-kernels-startup" / "gpuwm_kernels_startup" / "data" / "kernel-packs" / filename
    else:
        startup = data_path() / "kernel-packs" / filename
    return startup if startup.is_file() else local


def gfdleta_pack_path(identity):
    return unit_pack_path("gfdleta", identity)


def compiler_pack_path(identity):
    """Exact compiler patch images alongside the existing family baseline."""
    from woof.kernel_pack import binding_digest
    filename = "compiler-" + binding_digest(identity) + ".json.xz"
    local = DEFAULT_PACK.parent / "kernel-packs" / filename
    # Explicit/custom packs retain their own extensions. The release split
    # moves bytes only; compiler and source identities are unchanged.
    if DEFAULT_PACK != _default_pack_path() or local.is_file():
        return local
    try:
        from gpuwm_kernels_startup import data_path
    except ModuleNotFoundError as error:
        if error.name != "gpuwm_kernels_startup":
            raise
        root = Path(__file__).resolve().parents[1]
        return root / "gpuwm-kernels-startup" / "gpuwm_kernels_startup" / "data" / "kernel-packs" / filename
    return data_path() / "kernel-packs" / filename


def mskf_pack_path(identity):
    """Source-bound MSKF images for this exact compiler build."""
    from woof.kernel_pack import binding_digest
    return DEFAULT_PACK.parent / "kernel-packs" / ("mskf-" + binding_digest(identity) + ".json.xz")


def effective_options(options):
    """Apply the engine's compiler boundary when that engine provides one."""
    try:
        from woof.numerics import effective_options as engine_options
    except ModuleNotFoundError as error:
        if error.name != "woof.numerics":
            raise
        # Older supported engine wheels do not rewrite compiler options.
        return tuple(options)
    return engine_options(options)


def _warn_once(key, text):
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"woof: {text}", file=sys.stderr, flush=True)


def _site_roots():
    """The install roots CuPy writes into its own ``-I`` options (site-packages)."""
    try:
        import cupy
    except ImportError:
        return ()
    roots = []
    for package in (os.path.dirname(cupy.__file__), os.path.realpath(os.path.dirname(cupy.__file__))):
        root = os.path.dirname(package)
        if root and root not in roots:
            roots.append(root)
    return tuple(roots)


def portable_options(options, roots=None):
    """Options with the install's site-packages root replaced by a token.

    CuPy adds ``-I<site-packages>/cupy/_core/include`` (and the pip CUDA
    headers under ``<site-packages>/nvidia``) to every compile, so the same
    request from two venvs differs only in that prefix.  The headers under it
    are the bytes of the same pinned wheels, so the prefix is not part of what
    the compiler produces; an install whose headers come from somewhere else
    (a system toolkit) keeps its own path and misses by name.
    """
    roots = _site_roots() if roots is None else roots
    result = []
    for option in options:
        option = str(option)
        for root in roots:
            if option.startswith(("-I" + root + "/", "-I" + root + os.sep)):
                # The packs spell folders with "/"; Windows writes them with a backslash.
                option = "-I" + _SITE_TOKEN + option[2 + len(root):].replace(os.sep, "/")
                break
        result.append(option)
    return result


def local_options(options, roots=None):
    roots = _site_roots() if roots is None else roots
    if not roots:
        return [str(option) for option in options]
    return [str(option).replace("-I" + _SITE_TOKEN, "-I" + roots[0], 1) for option in options]


def _is_cuda_headers(option) -> bool:
    """Whether an include option names the CUDA toolkit's own headers: NVIDIA's wheels, or the toolkit CuPy found."""
    folder = str(option)[2:].replace(os.sep, "/") if str(option).startswith("-I") else ""
    if not folder:
        return False
    if folder.startswith(_SITE_TOKEN + "/nvidia/") or "/site-packages/nvidia/" in folder:
        return True
    from cupy import _environment
    toolkit = str(getattr(_environment, "get_cuda_path", lambda: None)() or "").replace(os.sep, "/").rstrip("/")
    if not toolkit or not folder.startswith(toolkit + "/"):
        return False
    # The toolkit may be /usr, which holds other folders: only where CUDA keeps its headers.
    inside = folder[len(toolkit) + 1:].rstrip("/")
    return inside == "include" or (inside.startswith("targets/") and inside.endswith("/include"))


def without_cuda_headers(options):
    """``options`` without the CUDA toolkit's header folder."""
    return [option for option in options if not _is_cuda_headers(option)]


def _without_cuda_folder(row):
    """A pack row as :func:`without_cuda_headers` leaves a request: that folder and its digest left out."""
    folders = [str(option) for option in row.get("options", ()) if str(option).startswith("-I")]
    changed = {**row, "options": without_cuda_headers(row.get("options", ()))}
    trees = row.get("include_trees")
    if trees is not None and len(trees) == len(folders):
        changed["include_trees"] = [tree for folder, tree in zip(folders, trees) if not _is_cuda_headers(folder)]
    return changed


_FIELDS = ("source", "options", "arch", "extra_source", "backend",
           "enable_cooperative_groups", "name_expressions", "log_stream",
           "cache_in_memory", "jitify", "to_ltoir")
#: cupy.cuda.compiler.compile_using_nvrtc, the route woof's direct-NVRTC
#: units (radiation, land, drag; woof.nvrtc_ptx_cache) take to keep
#: ``--ftz=false``.  It bypasses _compile_with_cache_cuda, so it is bridged
#: separately: 50 such modules on the default global suite.
_DIRECT_FIELDS = ("source", "options", "arch", "filename", "name_expressions",
                  "log_stream", "cache_in_memory", "jitify", "method")
DIRECT_ROUTE = "direct-nvrtc"
RAW_ROUTE = "raw-nvrtc"


class CompilerIdentityError(RuntimeError):
    """The loaded CuPy offers no key for the headers it compiles with: the prebuilt kernel images cannot be matched."""


def cupy_cache_key() -> str:
    """CuPy's own key over the headers it bundles, read where the loaded CuPy keeps it.

    CuPy up to 14.2 keeps one checksum of every bundled header, ``cupy._core.core.CUPY_CACHE_KEY`` (what the private
    ``cupy.cuda.compiler._get_cupy_cache_key`` returned).  14.3.0 (PyPI, 17 Dec 2026) removed that function and keys
    each kernel by the header groups its source includes (``cupy._core._header_cache_keys``); its ``full`` key is the
    checksum of every group, the same role.  THE BREAKAGE THIS PREVENTS: woof called the removed function, so a fresh
    install that took 14.3.0 could not name its compiler, skipped every prebuilt kernel image and compiled them all
    (start state 153 s on an RTX 5090, 3.0.16 and 3.0.17 before the cap).  Neither found: CompilerIdentityError, named
    by ``woof doctor``."""
    try:
        from cupy._core import _header_cache_keys
    except ImportError:
        _header_cache_keys = None
    keys = getattr(_header_cache_keys, "HEADER_CACHE_KEYS", None)
    if isinstance(keys, dict) and isinstance(keys.get("keys"), dict) and keys["keys"].get("full"):
        return str(keys["keys"]["full"])
    try:
        from cupy._core import core
    except ImportError as error:
        raise CompilerIdentityError(f"cupy._core is not importable: {error}") from error
    key = getattr(core, "CUPY_CACHE_KEY", None)
    if key:
        return str(key)
    import cupy
    raise CompilerIdentityError(
        f"CuPy {getattr(cupy, '__version__', '?')} has neither cupy._core.core.CUPY_CACHE_KEY (CuPy up to 14.2) nor "
        "cupy._core._header_cache_keys (14.3): woof cannot name its kernel compiler, so no prebuilt kernel image "
        "is used and every kernel compiles at first use")


_SIGNATURES: dict = {}


def _signature(function):
    """``inspect.signature`` of a cached-route function (through woof's own wrappers), memoized; None when unreadable."""
    try:
        known = _SIGNATURES.get(function)
    except TypeError:
        known = None
    if known is not None:
        return known
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return None
    try:
        _SIGNATURES[function] = signature
    except TypeError:
        pass
    return signature


def cached_route_arguments(function, args, kwargs) -> dict:
    """The arguments of one call of CuPy's ``_compile_with_cache_cuda``, by name, as the loaded CuPy declares them.

    CuPy 14.3 dropped ``extra_source`` from the fourth place (its headers are keyed and added inside the function:
    ``use_bundled_headers`` and ``use_toolkit_headers``), so the names woof zipped onto positional arguments
    (:data:`_FIELDS`, CuPy 14.2's order) read its backend as ``extra_source`` and its cooperative-groups flag as the
    backend.  Bound by the live signature instead; CuPy 14.2's order only when the function hides it."""
    signature = _signature(function)
    if signature is not None:
        try:
            return dict(signature.bind_partial(*args, **kwargs).arguments)
        except TypeError:
            pass
    bound = dict(zip(_FIELDS, args))
    bound.update(kwargs)
    return bound


def cupy_header_route(function=None) -> bool:
    """Whether the loaded CuPy adds its header folders inside ``_compile_with_cache_cuda`` (14.3 and later).

    There the request that function receives is not what NVRTC compiles (the bundled and toolkit ``-I`` folders,
    and their order, are added after it), so woof serves and records those requests at the final NVRTC request
    (``raw-nvrtc``), which carries the folders and the program name NVRTC is given."""
    if function is None:
        from cupy.cuda import compiler
        function = compiler._compile_with_cache_cuda
    signature = _signature(function)
    if signature is None:
        return False
    parameters = signature.parameters
    return "extra_source" not in parameters and ("use_bundled_headers" in parameters
                                                 or "use_toolkit_headers" in parameters)


def _distribution(names):
    """``name==version`` of the first installed distribution in ``names``, else None."""
    from importlib import metadata
    for name in names:
        try:
            return f"{name}=={metadata.version(name)}"
        except metadata.PackageNotFoundError:
            continue
    return None


def compiler_identity():
    from woof.hip_backend import active,compiler_binding
    if active():return compiler_binding()
    import cupy
    from cupy.cuda import compiler
    from woof.certify.compile_platform import nvrtc_library
    if "torch" in sys.modules:
        # PyTorch's NVRTC of another CUDA major would be bound here: refused by name (woof.nvrtc_pairing).
        from woof.nvrtc_pairing import refuse_mismatched_nvrtc
        refuse_mismatched_nvrtc(where="woof kernel compiler")

    # getVersion loads NVRTC without compiling a probe or using a device.
    version = list(compiler._get_nvrtc_version())
    library = nvrtc_library()
    if library.get("status") != "resolved":
        raise ValueError("loaded NVRTC library digest is unavailable")
    return {"cupy": cupy.__version__, "nvrtc": version,
            "cupy_package": _distribution(("cupy-cuda13x", "cupy-cuda12x", "cupy")),
            "nvrtc_package": _distribution(("nvidia-cuda-nvrtc", "nvidia-cuda-nvrtc-cu13",
                                            "nvidia-cuda-nvrtc-cu12")),
            "nvrtc_library_sha256": library["sha256"],
            "cache_key": cupy_cache_key(),
            "use_ptx": bool(compiler._use_ptx), "use_pch": bool(compiler._use_pch),
            "debug": os.environ.get("CUPY_CUDA_COMPILE_WITH_DEBUG", "0")}


def source_hash(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def request_metadata(bound):
    # NVRTC never reads extra_source (CuPy hashes it into its cache key: the
    # concatenated CuPy headers, about 190 KB on every request).  Its digest
    # binds the row to the same headers at a fraction of the pack size.
    extra = bound.get("extra_source")
    return {"extra_source": extra if extra is None or str(extra).startswith("sha256:")
            else "sha256:" + source_hash(extra),
            "backend": bound.get("backend", "nvrtc"),
            "enable_cooperative_groups": bool(bound.get("enable_cooperative_groups", False)),
            "name_expressions": list(bound["name_expressions"]) if bound.get("name_expressions") else None,
            "jitify": bool(bound.get("jitify", False)),
            "to_ltoir": bool(bound.get("to_ltoir", False))}


def direct_metadata(filename):
    return {"route": DIRECT_ROUTE, "filename": str(filename or "kern.cu")}


def raw_metadata(bound):
    """Identity of an already-finalized NVRTC request, including its aliases."""
    return {"route": RAW_ROUTE, "filename": str(bound.get("filename", "kern.cu")),
            "name_expressions": (list(bound["name_expressions"])
                                 if bound.get("name_expressions") else None),
            "cache_in_memory": bool(bound.get("cache_in_memory", False)),
            "method": bound.get("method")}


def recipe(entry):
    """Turn a common recorded compiler argument into an AOT build entry."""
    source = entry["source"]
    if entry.get("route") == RAW_ROUTE:
        if (entry.get("jitify") or entry.get("log_stream") is not None
                or entry.get("cache_in_memory") or entry.get("method") is not None):
            raise ValueError("recorded route requires a different compiler backend or memory cache")
        return {"module_key": "nvrtc.raw." + source_hash(source), "source": source,
                "source_sha256": source_hash(source),
                "options": portable_options(entry.get("options", [])),
                "compiler_route": RAW_ROUTE,
                "compile_request": raw_metadata(entry)}
    if entry.get("route") == DIRECT_ROUTE:
        if entry.get("name_expressions") or entry.get("jitify") or entry.get("method") is not None:
            raise ValueError("recorded route requires linking or a different compiler backend")
        return {"module_key": "nvrtc.direct." + source_hash(source), "source": source,
                "source_sha256": source_hash(source),
                "options": portable_options(entry.get("options", [])),
                "compiler_route": DIRECT_ROUTE,
                "compile_request": direct_metadata(entry.get("filename"))}
    metadata = request_metadata(entry)
    if (metadata["backend"] != "nvrtc" or metadata["jitify"]
            or metadata["to_ltoir"] or metadata["enable_cooperative_groups"]):
        raise ValueError("recorded route requires linking or a different compiler backend")
    return {"module_key": "cupy.cache." + source_hash(source), "source": source,
            "source_sha256": source_hash(source),
            "options": portable_options(entry.get("options", [])),
            "compile_request": metadata}


@contextmanager
def capture_requests():
    """Record the complete real CuPy requests for a build catalog or a test.

    Up to CuPy 14.2 at ``_compile_with_cache_cuda``; on 14.3 (``cupy_header_route``) at the final NVRTC request, as
    the ``WOOF_AOT_RECORD`` recorder does, because the request the outer function receives there lacks the header
    folders CuPy adds after it.  THE BREAKAGE THIS PREVENTS (3.0.18 CuPy 14.3 card leg): with the outer hook alone,
    CuPy 14.3 skipped every request and this recorded nothing.
    """
    from cupy.cuda import compiler
    original = compiler._compile_with_cache_cuda
    raw = compiler._compile_using_nvrtc_no_warning
    rows = {}
    header_route = cupy_header_route(original)
    def keep(entry):
        rows[hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()] = entry
    def recording(*args, **kwargs):
        bound = cached_route_arguments(original, args, kwargs)
        if isinstance(bound.get("source"), str) and not header_route:
            keep({"source": bound["source"], "options": list(effective_options(bound.get("options") or ())),
                  "arch": bound.get("arch"), **request_metadata(bound)})
        return original(*args, **kwargs)
    def recording_raw(*args, **kwargs):
        bound = dict(zip(_DIRECT_FIELDS, args))
        bound.update(kwargs)
        entry = raw_entry(bound)
        if entry is not None:
            keep(entry)
        return raw(*args, **kwargs)
    compiler._compile_with_cache_cuda = recording
    if header_route:
        compiler._compile_using_nvrtc_no_warning = recording_raw
    try:
        yield rows
    finally:
        compiler._compile_with_cache_cuda = original
        if header_route:
            compiler._compile_using_nvrtc_no_warning = raw


class Pack:
    #: The install's NVRTC is another build than the images' (woof.kernel_pack.serving): its CUDA header folder,
    #: which goes with its NVRTC, is left out of the match; CuPy's headers and every other folder stay in it.
    other_build = False

    def __init__(self, path=None, identity=None):
        self.rows = []
        self.compiler = None
        self.reason = None
        from woof.hip_backend import active
        if active():
            self.reason = "hip_source_bound_images"
            self._by_key = {}
            self._architectures = set()
            return
        self._by_key = {}
        self._architectures = set()
        self._header_snapshots = {}
        if os.environ.get("WOOF_AOT", "").lower() in ("off", "0", "false", "no"):
            self.reason = "aot_disabled"
            return
        requested = path or os.environ.get("WOOF_AOT_PACK")
        path = Path(requested or DEFAULT_PACK)
        from woof.kernel_pack import compiler_of, read, serving
        try:
            measured = serving(compiler_identity()) if identity is None else identity
        except Exception as error:
            self.reason = "compiler_identity_unavailable"
            self.detail = type(error).__name__
            _warn_once(("identity",), "the CUDA compiler identity could not be measured "
                       f"({self.detail}); the prebuilt kernel pack is not used and modules compile on first use")
            return
        if isinstance(measured, dict) and measured.get("served_install"):
            self.other_build = True
        extension = None
        main = True
        if not requested and identity is None:
            main, extension = self._card_packs(measured)
        if not requested and main:
            for family in UNIT_PACK_FAMILIES:
                extra_path = unit_pack_path(family, measured)
                if family == "firstrun" and identity is None:
                    # The whole first-run pack, a pinned release asset staged
                    # on demand (woof.kernel_images), stands in for the
                    # wheel's trimmed one; without it the trimmed one serves.
                    from woof.kernel_images import bundle_path
                    extra_path = bundle_path(measured) or extra_path
                if not extra_path.is_file():
                    continue
                extra = Pack(extra_path, identity=measured)
                if extra.reason:
                    continue
                if extension is None:
                    extension = extra
                else:
                    extension.rows = [*extension.rows, *extra.rows]
                    extension._index()
        if not main:
            # Every card here is an older one: the other packs hold nothing for it.
            if extension is None:
                self.reason = "architecture_mismatch"
            else:
                self.__dict__.update(extension.__dict__)
            return
        profile = compiler_pack_path(measured)
        if not requested and profile.is_file():
            path = profile
        elif not requested:
            # The default GPU extra uses CUDA 12, while CUDA 13 remains
            # supported. Ship a compiler-family sidecar without replacing
            # the other family's pack. The exact identity and every entry
            # digest are still checked by read below; the name is only a
            # selection hint, never permission to load incompatible cubins.
            version = measured.get("nvrtc")
            if isinstance(version, (list, tuple)) and version:
                candidate = path.with_name(f"kernel-pack-cuda{int(version[0])}.json")
                if candidate.is_file():
                    path = candidate
        # Ports may add a compiler-bound pack without replacing the shared
        # family's existing images. This also covers a newer NVRTC patch on
        # a cold machine: the GFDL unit must not become a serial first-step
        # compilation merely because the older general pack cannot load.
        if extension is not None and not path.is_file():
            self.__dict__.update(extension.__dict__)
            return
        if not path.is_file():
            self.reason = "pack_missing"
            _warn_once(("missing", str(path)),
                       f"no prebuilt kernel pack at {path}; retained images and CuPy's disk cache "
                       "remain available; missing requests compile through NVRTC")
            return
        try:
            # Verify pack version stays unchanged across digest + parse (retry once if replaced mid-read)
            rows = None
            for _attempt in range(2):
                stat_before = path.stat()
                pack_digest = _pack_digest(path, stat_before)
                memo = (str(path), stat_before.st_size, stat_before.st_mtime_ns, pack_digest,
                        json.dumps(measured, sort_keys=True))
                cached_rows = _PACKS.get(memo)
                if cached_rows is not None and _version_match(path, stat_before):
                    rows = cached_rows
                    break
                parsed_rows = read(path, measured)
                if _version_match(path, stat_before) and _pack_digest(path, stat_before) == pack_digest:
                    _PACKS[memo] = parsed_rows
                    rows = parsed_rows
                    break
                rows = parsed_rows
            self.rows = rows
            if extension is not None:
                self.rows = [*rows, *extension.rows]
            self.compiler = measured
        except (OSError, ValueError, TypeError, KeyError, lzma.LZMAError) as error:
            if extension is not None:
                self.__dict__.update(extension.__dict__)
                return
            self.reason = "pack_invalid_or_compiler_mismatch"
            self.detail = str(error)
            built = compiler_of(path)
            if not built:
                text = (f"the prebuilt kernel pack is unreadable ({self.detail}); retained images and "
                        "CuPy's disk cache remain available; missing requests compile through NVRTC")
            else:
                text = ("the prebuilt kernel pack was built with " + _compiler_words(built)
                        + "; this install has " + _compiler_words(measured) + "; retained images and "
                        "CuPy's disk cache remain available; missing requests compile through NVRTC"
                        + (f". To start from the pack: pip install {_wanted(built)}" if _wanted(built) else ""))
            _warn_once(("mismatch", str(path)), text)
            return
        self._index()

    @staticmethod
    def _card_packs(measured):
        """(whether the packs of :data:`ARCHITECTURES` apply here, the joined files of the older cards or None).

        With no card readable the main packs apply, as they do for a card neither list names."""
        from woof.cards import installed_architectures
        from woof.kernel_images import card_bundle_path
        cards = installed_architectures()
        older = [sm for sm in cards if sm in OLDER_ARCHITECTURES]
        joined = None
        for sm in older:
            path = card_bundle_path(measured, sm)
            held = None if path is None else Pack(path, identity=measured)
            if held is None or held.reason:
                continue                     # said once where the file was looked for; that card's kernels compile
            if joined is None:
                joined = held
            else:
                joined.rows = [*joined.rows, *held.rows]
                joined._index()
        return len(older) < len(cards) or not cards, joined

    def _index(self):
        from woof.kernel_pack import holds_image
        self._by_key, self._architectures, self._by_image = {}, set(), {}
        for row in self.rows:
            self._by_key.setdefault(row.get("module_key"), []).append(row)
            self._architectures.add(row.get("arch"))
            if holds_image(row):
                self._by_image.setdefault(row.get("cubin_sha256"), row)

    def select(self, module_key, source, options, sm, *, metadata=None):
        if self.reason:
            return None, self.reason
        if sm not in self._architectures:
            held = ", ".join(sorted(self._architectures)) or "no architecture"
            _warn_once(("arch", sm), f"the prebuilt kernel pack holds {held}, not this "
                       f"card's {sm}; matching retained images and CuPy's disk cache remain available; "
                       "missing requests compile through NVRTC")
            return None, "architecture_mismatch"
        modules = self._by_key.get(module_key)
        if not modules:
            return None, "module_missing"
        architectures = [r for r in modules if r.get("arch") == sm]
        if not architectures:
            return None, "architecture_mismatch"
        # Shipped rows carry the source digest only (the text is in the recipe
        # catalog); a row that does carry its text must match it too.
        sources = [r for r in architectures if r.get("source_sha256") == source_hash(source)
                   and r.get("source", source) == source]
        if not sources:
            return None, "source_hash_mismatch"
        portable = portable_options(options)
        if self.other_build:
            options, portable = without_cuda_headers(options), without_cuda_headers(portable)
            sources = [_without_cuda_folder(row) for row in sources]
        compatible_options = [row for row in sources if row.get("options") == portable]
        if not compatible_options:
            return None, "options_mismatch"
        for row in compatible_options:
            if row.get("compile_request") == metadata:
                from woof.kernel_dependencies import (
                    forced_include, header_dependencies, include_tree_dependencies)
                from woof.kernel_pack import same_headers
                try:
                    if "include_trees" in row:
                        # The retained-image cache already uses this full-tree
                        # binding for CuPy/CCCL's conditional includes. Port it
                        # to shipped images instead of bypassing their guards.
                        if (forced_include(options)
                                or re.search(r'["<](?:/|\.\./)', source + ' '.join(options))):
                            raise ValueError("header dependency may escape the include roots")
                        with _BRIDGE_LOCK:
                            actual = include_tree_dependencies(options, self._header_snapshots)
                            # Images built where the toolkit folder held only
                            # compiler headers stay valid beside CUDA library
                            # headers this source never names (cupy[ctk]).
                            if not same_headers(actual, row["include_trees"]):
                                actual = include_tree_dependencies(
                                    options, self._header_snapshots, source=source)
                        if not same_headers(actual, row["include_trees"]):
                            return None, "header_tree_mismatch"
                    else:
                        # These rows bind no header: one this machine holds is refused.  One no folder holds was
                        # skipped by the compile that made the image (the Grell-Freitas unit's host-only <cstdlib>
                        # refused its image in every 3.0.18 pack).
                        dependencies = header_dependencies(source, options, skipped=set())
                        if dependencies:
                            return None, "external_header_dependency"
                except (OSError, ValueError) as error:
                    _warn_once(("unbound-header", str(error)), f"prebuilt image dependency is unbound; using ordinary compiler/cache: {error}")
                    return None, "unbound_header_dependency"
                return row, None
        return None, "compile_request_mismatch"

    def image(self, row):
        """The row's verified cubin bytes, or None when they fail their digest or do not unpack.

        A row that names its image by digest alone (woof.kernel_pack.SHARED_IMAGE: a CuPy 14.3 request whose image
        is byte for byte one a CuPy 14.2 row of another file holds) reads the bytes of the row of this pack set that
        holds them; they are checked against its own digest all the same."""
        from woof.kernel_pack import holds_image, image
        holder = row
        if not holds_image(row):
            holder = getattr(self, "_by_image", {}).get(row.get("cubin_sha256"))
            if holder is None:
                return None
        try:
            blob = image(holder)
        except ValueError as error:
            # Named once: a damaged group takes every image in it, and the run compiles those instead.
            _warn_once(("image", str(error)), f"{error}; the kernels it held compile through NVRTC")
            return None
        if blob[:4] != b"\x7fELF" or hashlib.sha256(blob).hexdigest() != row.get("cubin_sha256"):
            return None
        return blob

    def load(self, cp, cache_directory, module_key, source, options, sm, *, metadata=None):
        row, reason = self.select(module_key, source, options, sm, metadata=metadata)
        if row is None:
            return None, reason, None
        try:
            blob = self.image(row)
            if blob is None:
                return None, "cubin_digest_mismatch", None
            digest = row["cubin_sha256"]
            root = Path(cache_directory) / "gpuwm-aot"
            root.mkdir(parents=True, exist_ok=True)
            path = root / (digest + ".cubin")
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                fd, temporary = tempfile.mkstemp(prefix=".cubin-", dir=root)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(blob)
                    os.replace(temporary, path)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
            with _BRIDGE_LOCK:
                module = cp.RawModule(path=str(path))
                # CuPy memoizes path loads. Typedef name expressions can share
                # one image while carrying different aliases for its symbols.
                # Retain every compatible alias, including parallel prewarm loads.
                loaded = module.module
                if row.get("name_mapping"):
                    existing = dict(getattr(loaded, "mapping", None) or {})
                    if any(name in existing and existing[name] != symbol
                           for name, symbol in row["name_mapping"].items()):
                        return None, "name_mapping_conflict", None
                    loaded._set_mapping({**existing, **row["name_mapping"]})
            return module, None, row
        except (KeyError, ValueError, OSError, RuntimeError, lzma.LZMAError) as error:
            return None, "cubin_load_failed:" + type(error).__name__, None


def cache_compiler_banner(pack):
    """Reuse measured build metadata only for the same loaded compiler bytes.

    The shared fingerprint function still measures every other field itself.
    Its empty NVRTC program is replaced by the wheel's measured banner only
    while the live library digest matches. A changed library takes the original
    probe. No fingerprint fields are duplicated or inferred here.
    """
    banners = {row["nvrtc_banner"] for row in pack.rows
               if isinstance(row.get("nvrtc_banner"), str) and row["nvrtc_banner"]}
    if len(banners) != 1 or not pack.compiler:
        return
    from woof.certify import compile_platform
    banner = banners.pop()
    version = pack.compiler["nvrtc"]
    if not compile_platform.nvrtc_build(banner).startswith(f"{version[0]}.{version[1]}."):
        return
    if not compile_platform.nvrtc_build_id(banner).startswith("CL-"):
        return
    with _BRIDGE_LOCK:
        original = compile_platform.nvrtc_banner
        cached = getattr(original, "_gpuwm_aot_banners", None)
        if cached is None:
            cached = {}
            def measured_banner():
                library = compile_platform.nvrtc_library()
                if library.get("status") == "resolved":
                    known = cached.get(library["sha256"])
                    if known is not None:
                        return known
                return original()
            measured_banner._gpuwm_aot_banners = cached
            measured_banner.__wrapped__ = original
            compile_platform.nvrtc_banner = measured_banner
        cached[pack.compiler["nvrtc_library_sha256"]] = banner


def _compiler_words(identity) -> str:
    """'cupy-cuda13x==14.2.0 and nvidia-cuda-nvrtc==13.4.92', or the NVRTC alone for a pack bound to it alone."""
    nvrtc = identity.get("nvrtc_package") or "NVRTC " + str(identity.get("nvrtc"))
    cupy = identity.get("cupy_package") or identity.get("cupy_wheel") or (
        "CuPy " + str(identity["cupy"]) if identity.get("cupy") else None)
    return f"{cupy} and {nvrtc}" if cupy else nvrtc


def _wanted(identity) -> str:
    """What to install for a pack built with ``identity`` (its CuPy wheel at any release, when bound by binding)."""
    return " ".join(str(identity.get(key) or identity.get(alias)) for key, alias in
                    (("cupy_package", "cupy_wheel"), ("nvrtc_package", "nvrtc_package"))
                    if identity.get(key) or identity.get(alias))


def install(cp, pack=None):
    """Use shipped entries for CuPy-generated and engine RawModule requests.

    The common pack stays the format authority. This bridge handles the same
    source-bearing arguments the unchanged prewarm recorder already writes.
    It never changes CUDA source, launch operands or the step loop.
    """
    from woof.hip_backend import active, install as install_hip
    if active():
        install_hip()
        return
    with _BRIDGE_LOCK:
        try:
            selected = pack if pack is not None else Pack()
            _bridge(cp, selected)
            _raw_bridge(cp, selected)
            return selected
        finally:
            _install_recorder()


def _cache_directory(compiler):
    from woof.nvrtc_ptx_cache import _cache_directory as resolve
    return resolve(compiler)


def _bridge(cp, pack):
    selected = pack or Pack()
    cache_compiler_banner(selected)
    if not any("compile_request" in row for row in selected.rows):
        return
    from cupy.cuda import compiler
    previous = compiler._compile_with_cache_cuda
    while previous is not None:
        if getattr(previous, "_gpuwm_aot_bridge", False):
            return
        previous = getattr(previous, "__wrapped__", None)
    # Below the raw bridge (installed next) and the kernel plan's funnel.
    _install_compile_counter(compiler)
    original = compiler._compile_with_cache_cuda
    header_route = cupy_header_route(original)
    from woof.fp32 import source_for
    def loading(*args, **kwargs):
        bound = cached_route_arguments(original, args, kwargs)
        source = bound.get("source")
        if not isinstance(source, str):
            return original(*args, **kwargs)
        if header_route:
            # CuPy 14.3 adds its header folders after this point; its final request (raw-nvrtc, below) is served.
            return original(*args, **kwargs)
        # The binary32 form is chosen before the pack is asked: a pack holding the binary64 image of the same
        # source would otherwise serve it to a default run (woof.fp32).
        source = bound["source"] = source_for(source, bound.get("options"))
        args, kwargs = (), bound
        # This bridge sits outside woof's cached-compiler wrapper. Apply
        # the same numerical boundary before selecting a prebuilt image;
        # otherwise fast runs can load a no-contraction recipe that the
        # ordinary runtime would rewrite before compiling or caching.
        options = effective_options(bound.get("options") or ())
        metadata = request_metadata(bound)
        key = "cupy.cache." + source_hash(source)
        arch = bound.get("arch") or _compilation_target(xp=cp)
        sm = str(arch) if str(arch).startswith("sm_") else "sm_" + str(arch)
        started = time.perf_counter()
        module = None
        reason = "unsupported_compile_route"
        disabled = os.environ.get("WOOF_AOT", "").lower() in ("off", "0", "false", "no")
        if disabled:
            reason = "aot_disabled"
        elif bound.get("log_stream") is not None:
            reason = "compiler_log_requested"
        elif bound.get("cache_in_memory"):
            reason = "memory_only_cache_requested"
        elif (metadata["backend"] == "nvrtc" and not metadata["jitify"]
                and not metadata["to_ltoir"] and not metadata["enable_cooperative_groups"]):
            module, reason, _ = selected.load(
                cp, _cache_directory(compiler),
                key, source, options, sm, metadata=metadata)
            if reason == "module_missing":
                reason = "source_hash_not_in_pack"
        if module is not None:
            mark("aot", key, time.perf_counter() - started)
            return module.module
        result = original(*args, **kwargs)
        mark("jit", key, time.perf_counter() - started, reason=reason)
        return result
    loading._gpuwm_aot_bridge = True
    loading.__wrapped__ = original
    compiler._compile_with_cache_cuda = loading
    original_direct = compiler.compile_using_nvrtc
    def direct(*args, **kwargs):
        bound = dict(zip(_DIRECT_FIELDS, args))
        bound.update(kwargs)
        source = bound.get("source")
        if (not isinstance(source, str) or bound.get("name_expressions")
                or bound.get("log_stream") is not None or bound.get("cache_in_memory")
                or bound.get("jitify") or bound.get("method") is not None
                or os.environ.get("WOOF_AOT", "").lower() in ("off", "0", "false", "no")):
            return original_direct(*args, **kwargs)
        source = bound["source"] = source_for(source, bound.get("options"))
        args, kwargs = (), bound
        key = "nvrtc.direct." + source_hash(source)
        arch = bound.get("arch") or compiler._get_arch()
        sm = str(arch) if str(arch).startswith("sm_") else "sm_" + str(arch)
        started = time.perf_counter()
        row, reason = selected.select(key, source, effective_options(bound.get("options") or ()), sm,
                                      metadata=direct_metadata(bound.get("filename")))
        blob = None if row is None else selected.image(row)
        if blob is not None:
            mark("aot", key, time.perf_counter() - started)
            return blob, row.get("name_mapping")
        if row is not None:
            reason = "cubin_digest_mismatch"
        elif reason == "module_missing":
            reason = "source_hash_not_in_pack"
        result = original_direct(*args, **kwargs)
        mark("jit", key, time.perf_counter() - started, reason=reason)
        return result
    direct._gpuwm_aot_bridge = True
    direct.__wrapped__ = original_direct
    compiler.compile_using_nvrtc = direct


def _raw_bridge(cp, pack):
    """Serve final requests too: elementwise/reduction modules can bypass both outer routes."""
    from cupy.cuda import compiler
    original = compiler._compile_using_nvrtc_no_warning
    previous = original
    while previous is not None:
        if getattr(previous, "_gpuwm_aot_raw_bridge", False):
            return
        previous = getattr(previous, "__wrapped__", None)
    selected = pack or Pack()
    if not any(row.get("compiler_route") == RAW_ROUTE for row in selected.rows):
        return

    def raw(source, options=(), arch=None, filename="kern.cu", name_expressions=None,
            log_stream=None, cache_in_memory=False, jitify=None, method=None):
        options = effective_options(options)
        if isinstance(source, str) and not cache_in_memory:
            # As the kernel plan's funnel does (woof.kernel_warm_pack.program_name): CuPy names the program after its
            # cache entry, whose hash holds this install's folders, and NVRTC gets a name from the source instead.
            # THE BREAKAGE THIS PREVENTS (3.0.18 first-run check, CuPy 14.3): a process without the funnel (the
            # preparation's) asked for CUB's any and count_nonzero under the install's own name; no shipped row could
            # hold that name, and each fresh install compiled the four reductions.
            from woof.kernel_warm_pack import program_name
            filename = program_name(source, filename)
        def call():
            return original(source, options, arch, filename, name_expressions,
                            log_stream, cache_in_memory, jitify, method)
        if (not isinstance(source, str) or log_stream is not None or cache_in_memory
                or jitify or method is not None
                or os.environ.get("WOOF_AOT", "").lower() in ("off", "0", "false", "no")):
            return call()
        target = str(arch or compiler._get_arch()).removeprefix("sm_")
        # A cubin must not substitute for a PTX request, even on a supported SM.
        if compiler._get_arch_for_options_for_nvrtc(target)[1] != "cubin":
            return call()
        key = "nvrtc.raw." + source_hash(source)
        metadata = raw_metadata(dict(filename=filename, name_expressions=name_expressions,
                                     cache_in_memory=cache_in_memory, method=method))
        started = time.perf_counter()
        row, reason = selected.select(key, source, options, "sm_" + target, metadata=metadata)
        blob = None if row is None else selected.image(row)
        if blob is not None:
            mark("aot", key, time.perf_counter() - started)
            mapping = row.get("name_mapping")
            return blob, (dict(mapping) if isinstance(mapping, dict) else mapping)
        result = call()
        mark("jit", key, time.perf_counter() - started,
             reason="cubin_digest_mismatch" if row is not None else reason)
        return result
    raw._gpuwm_aot_raw_bridge = True
    raw.__wrapped__ = original
    compiler._compile_using_nvrtc_no_warning = raw


_RECORDED: dict = {}
_JOURNAL_LOCK = threading.RLock()


def _keep(entry):
    """Hold one recorded request, and write it to the journal ``<catalog>l`` now.

    The catalog itself is written at a normal exit.  A process that is stopped never gets there: the pre-warm is
    stopped when the forecast begins, its requests were lost, and packs built from the catalogs lacked them.
    """
    key = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
    with _JOURNAL_LOCK:
        new = key not in _RECORDED
        _RECORDED[key] = entry
        target = os.environ.get("WOOF_AOT_RECORD")
        if not new or not target:
            return
        journal = target.replace("{pid}", str(os.getpid())) + "l"
        lines = []
        if not os.path.exists(journal):
            try:
                lines = [{"compiler": compiler_identity()}]
            except Exception:  # as the catalog: requests are kept, no pack is built from an unnamed compiler
                lines = [{"compiler": {}}]
        with open(journal, "a", encoding="utf-8") as stream:
            stream.write("".join(json.dumps(line, sort_keys=True) + "\n" for line in (*lines, entry)))


def raw_entry(bound):
    """The recorded entry of a final NVRTC request, or None for one no pack row can serve."""
    if (not isinstance(bound.get("source"), str) or bound.get("jitify") or bound.get("log_stream") is not None
            or bound.get("cache_in_memory") or bound.get("method") is not None):
        return None
    from woof.kernel_warm_pack import program_name
    # the name NVRTC is given (the raw bridge and the plan's funnel both name the program from its source)
    bound = dict(bound, filename=program_name(bound["source"], bound.get("filename", "kern.cu")))
    return {"source": bound["source"],
            "options": list(effective_options(bound.get("options") or ())),
            **raw_metadata(bound)}


def record_raw(bound):
    """Record a final parent request even when its process future serves it."""
    if not os.environ.get("WOOF_AOT_RECORD"):
        return
    entry = raw_entry(bound)
    if entry is not None:
        _keep(entry)


def _install_recorder():
    """``WOOF_AOT_RECORD=<file>``: write every CUDA compile request this run makes.

    ``tools/build_kernel_aot.py`` builds this catalog into a family pack.
    It wraps outside the pack bridge, so served and compiled
    requests are both recorded; it never changes what is compiled or loaded.
    """
    target = os.environ.get("WOOF_AOT_RECORD")
    if not target:
        return
    # Parallel profile/ensemble workers must not replace each other's catalogs.
    # A literal {pid} in the requested filename selects one shard per process.
    target = target.replace("{pid}", str(os.getpid()))
    from cupy.cuda import compiler
    if getattr(compiler._compile_with_cache_cuda, "_gpuwm_aot_recorder", False):
        return
    cached, direct = compiler._compile_with_cache_cuda, compiler.compile_using_nvrtc
    raw = compiler._compile_using_nvrtc_no_warning

    header_route = cupy_header_route(cached)

    def recording_cached(*args, **kwargs):
        bound = cached_route_arguments(cached, args, kwargs)
        # CuPy 14.3: recorded at the final NVRTC request (recording_raw, the plan's funnel), where it is complete.
        if isinstance(bound.get("source"), str) and not header_route:
            _keep({"source": bound["source"], "options": list(effective_options(bound.get("options") or ())),
                  **request_metadata(bound)})
        return cached(*args, **kwargs)

    def recording_direct(*args, **kwargs):
        bound = dict(zip(_DIRECT_FIELDS, args))
        bound.update(kwargs)
        if isinstance(bound.get("source"), str) and not bound.get("name_expressions"):
            _keep({"source": bound["source"], "options": list(effective_options(bound.get("options") or ())),
                  **direct_metadata(bound.get("filename"))})
        return direct(*args, **kwargs)

    def recording_raw(*args, **kwargs):
        bound = dict(zip(_DIRECT_FIELDS, args))
        bound.update(kwargs)
        record_raw(bound)
        return raw(*args, **kwargs)

    for wrapper, original in ((recording_cached, cached), (recording_direct, direct),
                              (recording_raw, raw)):
        wrapper._gpuwm_aot_recorder = True
        wrapper.__wrapped__ = original
    compiler._compile_with_cache_cuda = recording_cached
    compiler.compile_using_nvrtc = recording_direct
    compiler._compile_using_nvrtc_no_warning = recording_raw

    def save():
        from woof.kernel_pack import write
        try:
            identity = compiler_identity()
        except Exception:
            identity = {}
        write(target, identity, list(_RECORDED.values()))
        Path(target + "l").unlink(missing_ok=True)  # the catalog holds every line of the journal
    import atexit
    atexit.register(save)


_EVENTS = []
#: Images served from a pack ("aot") and programs NVRTC really compiled ("jit"), per thread: the kernel plan loads
#: modules on several threads at once, and each module's progress event counts only its own thread's requests.
_COUNTS = threading.local()


def _count(source):
    counts = getattr(_COUNTS, "value", None)
    if counts is None:
        counts = _COUNTS.value = {"aot": 0, "jit": 0}
    counts[source] += 1


def mark(source, module_key, seconds, *, reason=None):
    # Startup only: compilation/cache loading never occurs on a warm step.
    with _BRIDGE_LOCK:
        _EVENTS.append({"source": source, "module_key": module_key,
                        "seconds": seconds, "reason": reason})
    if source == "aot":
        # A "jit" mark is the route's verdict, not a compile: its fall-through can
        # still load CuPy's disk cache or a raw-route image.  Compiles are counted
        # where NVRTC is called (_install_compile_counter, count_compile).
        _count("aot")


def count_compile():
    """One program compiled by NVRTC for this thread (in this process or a kernel-plan compile worker)."""
    _count("jit")


def _install_compile_counter(compiler):
    """Count, per thread, every call that reaches CuPy's NVRTC compile under the image bridges."""
    previous = compiler._compile_using_nvrtc_no_warning
    while previous is not None:
        if getattr(previous, "_gpuwm_nvrtc_counter", False):
            return
        previous = getattr(previous, "__wrapped__", None)
    original = compiler._compile_using_nvrtc_no_warning

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        _count("jit")
        return result
    counted._gpuwm_nvrtc_counter = True
    counted.__wrapped__ = original
    compiler._compile_using_nvrtc_no_warning = counted


def bridge_counts():
    """``{"aot": served, "jit": compiled}`` so far on this thread, or None while the image bridge's compile counter
    is not on CuPy's NVRTC route.

    The compile progress events (woof.kernel_compile_notice) read these: an image served from a pack is still
    written to the kernel cache, so counting cache files said "compiling GPU kernels" for modules that compiled
    nothing (3.0.8).
    """
    compiler = sys.modules.get("cupy.cuda.compiler")
    route = getattr(compiler, "_compile_using_nvrtc_no_warning", None)
    while route is not None and not getattr(route, "_gpuwm_nvrtc_counter", False):
        route = getattr(route, "__wrapped__", None)
    if route is None:
        return None
    return dict(getattr(_COUNTS, "value", None) or {"aot": 0, "jit": 0})


def receipt():
    with _BRIDGE_LOCK:
        return [dict(row) for row in _EVENTS]


#: Set (1/on/true) on a box whose image promises a matching kernel pack: ``woof go`` then refuses at its door,
#: before any fetch or preparation, when no prebuilt pack serves this install's compiler.
REQUIRED_ENV = "WOOF_KERNEL_PACK_REQUIRED"


def pack_status(identity=None) -> dict:
    """Which prebuilt kernel packs serve THIS install's compiler, read before any kernel loads.

    THE BREAKAGE (a storm-scale ensemble box, 10 Dec 2026): the engine venv held cupy-cuda12x 14.2.0 beside NVRTC
    13.2, the general pack for NVRTC 13 was built with cupy-cuda13x, and no first-run pack is pinned for that
    pair.  The run said so in one warning at its first kernel load and then compiled: 90-190 s of background
    pre-warm and 13.7-56.0 s inside step 1 on five members.  This answers the same question up front, so a
    box or a door can say it (or refuse) before the preparation, not after it.

    ``status``: ``matched`` (a pack for this exact compiler is on this machine: the compiler-patch pack, the
    family pack built for this identity, or the whole first-run pack), ``mismatched`` (none is; ``remedy`` names
    the install the family pack was built with), ``disabled`` (``WOOF_AOT=off``), ``hip`` (the ROCm backend
    binds its images otherwise) or ``unknown`` (the compiler identity cannot be measured).  Reads files only:
    no CUDA context, no compile.
    """
    from woof.kernel_pack import binding, binding_digest, compiler_of, serving

    if os.environ.get("WOOF_AOT", "").lower() in ("off", "0", "false", "no"):
        return {"status": "disabled", "reason": "WOOF_AOT is off"}
    try:
        from woof.hip_backend import active
        if active():
            return {"status": "hip", "reason": "the ROCm backend binds its own images"}
        measured = serving(compiler_identity()) if identity is None else identity
    except Exception as error:  # noqa: BLE001 - a status, never a failure
        return {"status": "unknown", "reason": f"compiler identity unavailable ({type(error).__name__}: {error})"}
    # Packs are bound to the NVRTC build (woof.kernel_pack.binding), not the CuPy release; identity_sha256 names
    # that binding, as the pack files and the release assets are named.
    out = {"compiler": {key: measured.get(key) for key in ("cupy_package", "nvrtc_package", "nvrtc", "cupy")},
           "identity_sha256": binding_digest(measured), "served_by": []}
    if measured.get("served_install"):
        out["served_install"] = measured["served_install"]
    profile = compiler_pack_path(measured)
    if profile.is_file():
        out["served_by"].append({"pack": "compiler", "path": str(profile)})
    version = measured.get("nvrtc")
    family = None
    if isinstance(version, (list, tuple)) and version:
        family = DEFAULT_PACK.with_name(f"kernel-pack-cuda{int(version[0])}.json")
    if family is None or not family.is_file():
        family = DEFAULT_PACK
    built = compiler_of(family) if family.is_file() else None
    out["family_pack"] = {"path": str(family), "present": family.is_file(),
                          "built_with": None if not built else {key: built.get(key) for key in (
                              "cupy_package", "nvrtc_package", "nvrtc", "cupy")}}
    if built and binding(built) == binding(measured):
        out["served_by"].append({"pack": "family", "path": str(family)})
    try:
        from woof.kernel_images import bundle_pin, on_this_machine
        pin = bundle_pin(measured)
        here = on_this_machine(measured)
    except Exception:  # noqa: BLE001
        pin = here = None
    out["firstrun"] = {"pinned": None if pin is None else pin.get("filename"),
                       "on_this_machine": None if here is None else str(here)}
    if here is not None:
        out["served_by"].append({"pack": "firstrun", "path": str(here)})
    for name in UNIT_PACK_FAMILIES:
        unit = unit_pack_path(name, measured)
        if unit.is_file() and not (name == "firstrun" and here is not None):
            out["served_by"].append({"pack": name, "path": str(unit)})
    if out["served_by"]:
        out["status"] = "matched"
        return out
    out["status"] = "mismatched"
    wanted = _wanted(built) if built else ""
    have = _compiler_words(measured)
    out["reason"] = (f"no prebuilt kernel pack serves {have}"
                     + (f"; the family pack was built with {wanted}" if wanted else "")
                     + (f"; the whole first-run pack {pin['filename']} is pinned but not on this machine"
                        if pin is not None else "; no whole first-run pack is pinned for it")
                     + ": every kernel the shipped images do not hold compiles at first use")
    major = int(version[0]) if isinstance(version, (list, tuple)) and version else None
    have_wheel = str(measured.get("cupy_package") or "").partition("==")[0]
    if wanted:
        out["remedy"] = f"pip install {wanted}"
    elif major in (12, 13):
        # The extra of this NVRTC's CUDA major resolves the pair the first-run images are built for; a CuPy wheel of
        # the other major (the storm-scale box: cupy-cuda12x beside NVRTC 13.2) leaves first.
        out["remedy"] = ((f"pip uninstall {have_wheel} && " if have_wheel and have_wheel != f"cupy-cuda{major}x" else "")
                         + f"pip install 'recast-woof[gpu-cu{major}]'")
    else:
        out["remedy"] = "install recast-woof[gpu-cu13] (or recast-woof[gpu-cu12]) so CuPy and NVRTC are a pair a pack is built for"
    if pin is not None and here is None:
        out["remedy"] += f"; or stage {pin['filename']} (woof.kernel_images)"
    return out


def pack_required() -> bool:
    return os.environ.get(REQUIRED_ENV, "").strip().lower() in ("1", "on", "true", "yes")


def main(argv=None) -> int:
    """``python -m woof.kernel_aot check [--require]``: which prebuilt pack serves this install, as JSON.

    Exit 0 when a pack matches (or the question does not apply); with ``--require`` (or
    ``WOOF_KERNEL_PACK_REQUIRED=1``) exit 3 when none does, so a box's boot can refuse an engine install
    that would compile its kernels inside the first forecast step.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="python -m woof.kernel_aot",
                                     description="Report which prebuilt kernel pack serves this install.")
    parser.add_argument("action", choices=("check",))
    parser.add_argument("--require", action="store_true",
                        help=f"exit 3 when no pack matches (also {REQUIRED_ENV}=1)")
    args = parser.parse_args(argv)
    status = pack_status()
    print(json.dumps(status, sort_keys=True))
    if status.get("status") == "mismatched":
        print(f"woof: {status['reason']}. Next: {status['remedy']}", file=sys.stderr, flush=True)
        if args.require or pack_required():
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

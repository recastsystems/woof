"""Load source-bound prebuilt cubins from pinned on-demand kernel packs.

The installed on-demand-assets manifest selects the exact compiler identity
before fetching a CUDA-family pack. Verified assets live in the user cache;
a private checkout and an offline source can also supply the pinned bytes.
No kernel pack is read from package data. Every loaded pack still passes the
kernel_pack codec's exact compiler and entry checks. An unavailable asset
retains the NVRTC compile path and prints its reason and staging remedy once.
"""
from __future__ import annotations

from woof.backend import compilation_target as _compilation_target

import base64
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

#: Ada (sm_89: RTX 4090, L40S), Hopper (sm_90: H100, H200), Blackwell
#: datacenter (sm_100: B200) and Blackwell RTX (sm_120: RTX 5090, RTX PRO 6000).
ARCHITECTURES = ("sm_89", "sm_90", "sm_100", "sm_120")
#: Turing cards (sm_75), Ampere data-centre cards (sm_80) and Ampere cards (sm_86).  Each has a
#: file of its own for each compiler a fresh install gets, so no other card downloads their images.  THE BREAKAGE THIS
#: ENDS (0.7.13): the packs held nothing for these cards, a first forecast on one compiled every kernel, and it said so
#: only after the whole pack for the other cards had been downloaded.
OLDER_ARCHITECTURES = ("sm_75", "sm_80", "sm_86")
_BRIDGE_LOCK = threading.RLock()
_SITE_TOKEN = "@SITE@"
#: The packs and recipes come from gpuwm-hex and name the engine's header folders ``gpuwm/...``; here the same files are in
#: ``woof/...``.  THE BREAKAGE THIS PREVENTS (1.2.11): TEMPO's kernels and the small ones of the GFS v17 surface, 25 for
#: each card family, were in the pack under the other name, so an installed WOOF compiled them at first use.
#: tests/test_hex_pack_header_folder.py holds the header files these kernels read to the ones the packs were built with.
_PACK_ENGINE = "-I" + _SITE_TOKEN + "/gpuwm/"
_OWN_ENGINE = "-I" + _SITE_TOKEN + "/woof/"
_PACKS: dict = {}
#: The CuPy header key each pack of :data:`_PACKS` was built under.
_PACK_BUILT: dict = {}
#: Pack file digests of this process, by (path, device, inode, size, mtime_ns, ctime_ns).
_PACK_DIGESTS: dict = {}
_PACK_DIGEST_LOCK = threading.Lock()


def _pack_digest(path, stat):
    """SHA-256 of the pack file, hashed once per process for one version of the file.

    THE COST THIS REMOVES (RRFS hrrrv5, 2026-10-29, rrfs-speed glue finding): every Pack() hashed the whole pack
    file again, about 0.5 s per StrictPhysicsKernelCache with the NVRTC fingerprint, ~5 per rank start.  The key
    adds inode and ctime to the size and mtime the rows memo uses: a copy or an in-place edit gets a new ctime (the
    kernel sets it on every write and no copy tool can carry it over), so an edited pack is hashed again.

    THE BREAKAGE THE RACY RULE PREVENTS (hex 0.5.0 sealing pass, 2026-11-02, test_envelope_corruption_and_compiler_change):
    ctime comes from the kernel's coarse clock, so an in-place edit inside the same tick as the hash left device,
    inode, size, mtime (set back with utime) and ctime all equal, and the remembered digest admitted an altered pack.
    As in woof.hex.file_digest, a version changed within RACY_SECONDS of the hash is never remembered, and neither is
    a version that changed while it was read.
    """
    from woof.hex.file_digest import RACY_SECONDS

    def version(status):
        return (str(path), status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)

    key = version(stat)
    with _PACK_DIGEST_LOCK:
        known = _PACK_DIGESTS.get(key)
    if known is not None:
        return known
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    changed = max(stat.st_mtime_ns, stat.st_ctime_ns)
    if time.time_ns() - changed >= RACY_SECONDS * 1e9 and version(Path(path).stat()) == key:
        with _PACK_DIGEST_LOCK:
            _PACK_DIGESTS[key] = digest
    return digest
_WARNED: set = set()


def effective_options(options):
    """Apply the engine's compiler boundary when that engine provides one."""
    try:
        from woof.numerics import effective_options as engine_options
    except ModuleNotFoundError as error:
        if error.name != "woof.numerics":
            raise
        # Older supported engine wheels do not rewrite compiler options.
        return tuple(options)
    options = engine_options(options)
    # Older engine builds apply WRF controls only at Program.compile. Bind
    # those same controls before this package's image keys as well. Newer
    # engines already do this; the shared normalizer is idempotent.
    if os.environ.get("GPUWM_WRF_EXACT", "0") == "1":
        from woof.wrf_exact import effective_options as wrf_options
        options = wrf_options(options)
    return options


def compiled_text(source, options):
    """The text the engine compiles for this request: its own rewrites of a unit are made on the way to the compiler.

    woof wraps CuPy's two compile entries and changes some units there (:func:`woof.fp32.source_for`: the binary32 form and
    the saturation fits a cold column needs in a plain run, the searches with one way out in every run). The pack is asked
    outside that wrapper.

    THE BREAKAGE THIS PREVENTS (0.7.15, 22 Dec 2026): a unit was looked up by its text before those rewrites, and the pack
    held an image of that text, so a run with the pack computed without the engine's repairs and a run without it with them.
    A process whose engine has not wrapped the compiler compiles the text as it is."""
    try:
        from cupy.cuda import compiler
    except ImportError:              # nothing is compiled here
        return source
    if not isinstance(source, str) or not (getattr(compiler, "_gpuwm_numerics_fast", False)
                                           or getattr(compiler, "_gpuwm_wrf_exact", False)):
        return source
    try:
        from woof.fp32 import source_for
    except ImportError:              # an engine without rewrites
        return source
    return source_for(source, options)


@lru_cache(maxsize=None)
def _folder_text(folder):
    """The digest of every file of an include folder, by name: what a unit that includes from it is compiled with."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(folder).glob("*") if p.is_file()):
        digest.update(path.name.encode("utf-8") + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def included_text(text, options):
    """The digests of the ``-I`` folders a unit's own ``#include "..."`` lines are read from; empty for a unit without one."""
    if not re.search(r'^\s*#\s*include\s*"', text, re.MULTILINE):
        return []
    return [_folder_text(str(option)[2:]) for option in options or () if str(option).startswith("-I")]


def stored_image_name(source, options, arch):
    """The name a finished image is kept under on disk: the compiler, the card family, the options and the text compiled.

    THE BREAKAGE THIS PREVENTS (0.7.15, 22 Dec 2026): the stores were named by the text as it was asked for, before the
    engine's rewrites (:func:`compiled_text`), and nothing in the name said which engine made the image.  A machine that had
    run once kept its images when a later woof repaired a unit, without a word.

    The compiler is named by its measured build and library, not by ``nvrtc.getVersion()``: two builds of one version have
    given different kernels."""
    from .compile_contract import compile_platform_binding
    text = compiled_text(source, options)
    parts = ("compiled text", compile_platform_binding()["sha256"], str(arch).removeprefix("sm_"),
             *map(str, effective_options(tuple(options))), *included_text(text, options), text)
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


@contextmanager
def preserve_final_options():
    """Keep finalized replay/build options intact in an isolated CPU compiler.

    A pack builder compiles strict and fast rows in one process. Its default
    fast engine hook must not strip a strict row's explicit no-FMA option.
    """
    try:
        import woof.numerics as engine_numerics
    except ModuleNotFoundError as error:
        if error.name != "woof.numerics":
            raise
        yield
        return
    if hasattr(engine_numerics, "preserve_final_options"):
        with engine_numerics.preserve_final_options():
            yield
        return
    previous = engine_numerics._mode
    engine_numerics._mode = "strict"
    try:
        yield
    finally:
        engine_numerics._mode = previous


def _warn_once(key, text):
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"woof hex: {text}", file=sys.stderr, flush=True)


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
            if option.startswith("-I" + root + "/"):
                option = "-I" + _SITE_TOKEN + option[2 + len(root):]
                if option.startswith(_OWN_ENGINE):
                    option = _PACK_ENGINE + option[len(_OWN_ENGINE):]
                break
        result.append(option)
    return result


_PIP_TOOLKIT = re.compile(r"-I" + re.escape(_SITE_TOKEN) + r"/nvidia/[^/]+/include$")


def _toolkit_folders():
    """The ``-I`` options of this process that name the installed CUDA toolkit's own headers, in portable form."""
    try:
        from .cupy_compat import cupy_include_options
        found = portable_options(cupy_include_options())
    except Exception:  # noqa: BLE001 - no CuPy here: nothing it adds can be in a request
        return ()
    return tuple(option for option in found if "/cupy/_core/include" not in option)


def without_toolkit(options):
    """Portable options without the CUDA toolkit's header folder.

    The folder says where the compiler finds the toolkit's headers, and a finished image needs none.  THE BREAKAGE: an
    install that takes CUDA from the system, or from another CUDA major than the pack, names another folder, and every
    kernel CuPy writes itself compiled on first use."""
    here = _toolkit_folders()
    return [option for option in options if option not in here and not _PIP_TOOLKIT.match(option)]


def local_options(options, roots=None):
    roots = _site_roots() if roots is None else roots
    if not roots:
        return [str(option) for option in options]
    return [str(option).replace(_PACK_ENGINE, _OWN_ENGINE, 1).replace("-I" + _SITE_TOKEN, "-I" + roots[0], 1)
            for option in options]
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
    from woof.hip_backend import active, compiler_binding
    if active():
        return compiler_binding()
    import cupy
    from cupy.cuda import compiler
    from woof.certify.compile_platform import nvrtc_library

    from . import cupy_compat

    # getVersion loads NVRTC without compiling a probe or using a device.
    version = list(cupy_compat.nvrtc_version(compiler))
    library = nvrtc_library()
    if library.get("status") != "resolved":
        raise ValueError("loaded NVRTC library digest is unavailable")
    return {"cupy": cupy.__version__, "nvrtc": version,
            "cupy_package": _distribution(("cupy-cuda13x", "cupy-cuda12x", "cupy")),
            "nvrtc_package": _distribution(("nvidia-cuda-nvrtc", "nvidia-cuda-nvrtc-cu13",
                                            "nvidia-cuda-nvrtc-cu12")),
            "nvrtc_library_sha256": library["sha256"],
            # CuPy's own key through 14.2 (packs built there still match); a derived key on 14.3, which has none.
            "cache_key": cupy_compat.cache_key(compiler),
            "use_ptx": bool(compiler._use_ptx), "use_pch": bool(compiler._use_pch),
            "debug": os.environ.get("CUPY_CUDA_COMPILE_WITH_DEBUG", "0")}


def default_pack(identity, arch=None):
    """Resolve a pinned on-demand pack (``arch``: that card's kernels only), or None for the NVRTC compile path."""
    explicit = os.environ.get("WOOF_HEX_AOT_PACK")
    if explicit:
        return Path(explicit)
    from woof.hex import assets
    path, reason = assets.resolve_pack(identity, arch)
    if path is None and reason and reason.startswith("no prebuilt kernels for"):
        _warn_once(("arch", arch), f"{reason}; every CUDA module compiles through NVRTC on first use")
    elif path is None and not assets.is_inspection():
        _warn_once(("asset-unavailable",), pack_defect_line(identity, reason))
    return path


def card_packs(identity, cards=None):
    """(whether the pack of :data:`ARCHITECTURES` applies here, the files of the older cards in this machine).

    With no card readable (a build, an inspection) the main pack applies, as it does for a card no list names."""
    from woof.hex import assets
    from ..cards import installed_architectures
    cards = installed_architectures() if cards is None else tuple(cards)
    older = [sm for sm in cards if sm in OLDER_ARCHITECTURES]
    paths = []
    for sm in older:
        path, reason = assets.resolve_pack(identity, card=sm)
        if path is not None:
            paths.append(path)
            if not assets.is_inspection():
                _warn_once(("card-file", sm), f"prebuilt kernels for this card ({sm}): {Path(path).name}")
        elif not assets.is_inspection():
            _warn_once(("card-asset", sm), f"no prebuilt kernels for this card ({sm}): {reason}; its kernels compile on "
                       "first use and are kept for later runs")
    return len(older) < len(cards) or not cards, paths


def pack_defect_line(identity, reason):
    """The one line a run without a prebuilt kernel pack logs: a DEFECT naming the loaded NVRTC.

    THE BREAKAGE THIS NAMES: with no pack for the loaded NVRTC every CUDA module of the route compiles through
    NVRTC on one host thread before the first step while the card waits (114 s on a rented machine, x1.163842 hrrrv5,
    2026-11-06). The old note read as routine. A pack serves every NVRTC of its CUDA major since 0.7.15, so this
    line means that the pack is not on this machine and could not be fetched, or that no pack exists for the major.
    """
    identity = identity if isinstance(identity, dict) else {}
    version = identity.get("nvrtc")
    version = ".".join(str(part) for part in version) if isinstance(version, (list, tuple)) else str(version)
    package = identity.get("nvrtc_package") or "no pip NVRTC distribution (system library)"
    library = str(identity.get("nvrtc_library_sha256") or "unknown")[:12]
    return (f"DEFECT: no prebuilt kernel pack for the loaded NVRTC {version} ({package}, library sha256 "
            f"{library}): {reason}; every CUDA module compiles through NVRTC on one host thread before the first "
            "step; stage the pack (`woof hex fetch-assets`, WOOF_HEX_ASSETS_FROM=<dir>)")


def source_hash(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def request_metadata(bound):
    # NVRTC never reads extra_source (CuPy hashes it into its cache key: the
    # concatenated CuPy headers, about 190 KB on every request).  Its digest
    # binds the row to the same headers at a fraction of the pack size.
    from .cupy_compat import set_flags

    extra = bound.get("extra_source")
    return {"extra_source": extra if extra is None or str(extra).startswith("sha256:")
            else "sha256:" + source_hash(extra),
            "backend": bound.get("backend", "nvrtc"),
            "enable_cooperative_groups": bool(bound.get("enable_cooperative_groups", False)),
            "name_expressions": list(bound["name_expressions"]) if bound.get("name_expressions") else None,
            "jitify": bool(bound.get("jitify", False)),
            "to_ltoir": bool(bound.get("to_ltoir", False)),
            # CuPy 14.3's header flags key the image; absent on 14.2, so its rows are unchanged.
            **set_flags(bound)}


def _bind_cached(function, args, kwargs):
    """A ``_compile_with_cache_cuda`` call named by the loaded CuPy's parameters (14.3 dropped extra_source)."""
    from .cupy_compat import bind_cached_compile
    return bind_cached_compile(function, args, kwargs)


#: Stands for CuPy 14.2's header text in a request of a CuPy that passes none.  NVRTC never reads that text; the headers
#: themselves are checked by :meth:`Pack.recorded`.
ANY_HEADER_TEXT = object()


def direct_metadata(filename, cache_in_memory=False):
    # CuPy gives NVRTC an empty program name for in-memory direct calls.
    # Keep those images distinct from the filename-bearing disk route.
    metadata = {"route": DIRECT_ROUTE, "filename": str(filename or "kern.cu")}
    if cache_in_memory:
        metadata["cache_in_memory"] = True
    return metadata


def recipe(entry):
    """Turn a common recorded compiler argument into an AOT build entry."""
    source = entry["source"]
    if entry.get("route") == RAW_ROUTE:
        return {"module_key": "nvrtc.raw." + source_hash(source), "source": source,
                "source_sha256": source_hash(source),
                "options": portable_options(entry.get("options", [])),
                "compiler_route": RAW_ROUTE,
                "compile_request": {"route": RAW_ROUTE, "filename": entry["filename"]}}
    if entry.get("route") == DIRECT_ROUTE:
        if entry.get("name_expressions") or entry.get("jitify") or entry.get("method") is not None:
            raise ValueError("recorded route requires linking or a different compiler backend")
        return {"module_key": "nvrtc.direct." + source_hash(source), "source": source,
                "source_sha256": source_hash(source),
                "options": portable_options(entry.get("options", [])),
                "compiler_route": DIRECT_ROUTE,
                "compile_request": direct_metadata(entry.get("filename"), entry.get("cache_in_memory", False))}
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
    """Record the complete real CuPy requests for a build catalog or a test."""
    from cupy.cuda import compiler
    original = compiler._compile_with_cache_cuda
    rows = {}
    def recording(*args, **kwargs):
        from woof.numerics import effective_options
        bound = _bind_cached(original, args, kwargs)
        if isinstance(bound.get("source"), str):
            entry = {"source": compiled_text(bound["source"], bound.get("options")),
                     "options": list(effective_options(bound.get("options") or ())),
                     "arch": bound.get("arch"), **request_metadata(bound)}
            key = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
            rows[key] = entry
        return original(*args, **kwargs)
    compiler._compile_with_cache_cuda = recording
    try:
        yield rows
    finally:
        compiler._compile_with_cache_cuda = original


#: Images proven to run the same code as the ones another CuPy's headers give (tools/prove_pack_cupy.py writes it).
PROVEN_HEADERS = "pack-cupy-headers.v1.json"


def proven_images(headers, compiler=None):
    """``{source as the loaded CuPy writes it: source the pack's row was built from}`` for one CuPy header key.

    COMPILER is the package that made the pack's images. A kernel that runs the same code under one CUDA major's compiler
    and not under the other's is named for the first alone (``one_compiler``); the other's pack holds a second image of it.

    THE BREAKAGE THIS PREVENTS (0.7.15's packs, 21 Dec 2026): four kernels whose CUDA 12 image changed with CuPy 14.3's
    headers were left out of the table for both majors, and a CUDA 13 install, whose image was proven the same, compiled two
    of them in every first run."""
    from importlib import resources
    try:
        table = json.loads(resources.files("woof.hex.data").joinpath(PROVEN_HEADERS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    row = table.get("headers", {}).get(str(headers)) or {}
    return {**(row.get("sources") or {}), **((row.get("one_compiler") or {}).get(compiler) or {})}


class Pack:
    #: None when the pack was built under the loaded CuPy's headers; else the images proven for those headers.
    proven = None
    _pinned = None
    #: The sources the pack holds an image of made with the loaded CuPy's own headers (rows with ``cupy_headers``).
    under_headers = frozenset()
    headers = None

    def __init__(self, path=None, identity=None):
        self.rows = []
        self.compiler = None
        #: The compiler that made the pack's images; ``compiler`` is the one installed here, which need not be it.
        self.built = None
        self.reason = None
        from woof.hip_backend import active
        if active():
            self.reason = "hip_source_bound_images"
            self._by_key = {}
            self._architectures = set()
            return
        self._by_key = {}
        self._architectures = set()
        if os.environ.get("WOOF_HEX_AOT", "").lower() in ("off", "0", "false", "no"):
            self.reason = "aot_disabled"
            return
        requested = path or os.environ.get("WOOF_HEX_AOT_PACK")
        from woof.hex.assets import by_card, card_architecture
        from woof.hex.cards import installed_architectures
        from woof.hex.kernel_pack import compiler_of
        try:
            measured = compiler_identity() if identity is None else identity
        except Exception as error:
            self.reason = "compiler_identity_unavailable"
            self.detail = type(error).__name__
            _warn_once(("identity",), "the CUDA compiler identity could not be measured "
                       f"({self.detail}); the prebuilt kernel pack is not used and modules compile on first use")
            return
        main, others = (True, []) if requested else card_packs(measured)
        if requested:
            path = Path(requested)
        elif not main:
            path = None
        else:
            arch = card_architecture()
            if arch in OLDER_ARCHITECTURES:
                arch = next((sm for sm in installed_architectures() if sm in ARCHITECTURES), None)
            #: The pinned pack comes card by card: the compiler, and the cards already asked for (:meth:`holds`).
            self._pinned = (measured, {arch})
            if arch is None and by_card(measured):
                self.compiler = measured   # no card in this process: the file of the card a request names is read then
                if not others:
                    return
                path = None
            else:
                path = default_pack(measured, arch)
        if path is None:
            if not others:
                self.reason = "pack_missing"
                return
            path, *others = others
        if not path.is_file():
            self.reason = "pack_missing"
            _warn_once(("missing", str(path)),
                       f"no prebuilt kernel pack at {path}; every CUDA module compiles through NVRTC "
                       "on first use; stage with `woof hex fetch-assets` or WOOF_HEX_ASSETS_FROM=<dir>")
            return
        try:
            memo, self.rows = self._read(path, measured)
            self.resident_identity = memo
            self.compiler = measured
            self._read_headers(memo, measured, self.rows)
            self._join(others, measured)
        except (OSError, ValueError, TypeError, KeyError, lzma.LZMAError) as error:
            self.reason = "pack_invalid_or_compiler_mismatch"
            self.detail = str(error)
            built = compiler_of(path)
            if not built:
                text = (f"the prebuilt kernel pack is unreadable ({self.detail}); every CUDA module "
                        "compiles through NVRTC on first use (minutes on a fresh box)")
            else:
                text = ("the prebuilt kernel pack was built with other CuPy compile switches "
                        f"(use_ptx, use_pch, debug: {built.get('use_ptx')}, {built.get('use_pch')}, {built.get('debug')}) "
                        f"than this process has ({measured.get('use_ptx')}, {measured.get('use_pch')}, "
                        f"{measured.get('debug')}), so it is not used; exact warm artifacts are tried before NVRTC. "
                        "Unset CUPY_CUDA_COMPILE_WITH_DEBUG and the CUPY_COMPILE_WITH_* variables to start from the pack")
            _warn_once(("mismatch", str(path)), text)
            return
        self._index(self.rows)

    @staticmethod
    def _read(path, measured):
        """(the memo of this version of the pack file, its rows), read once per process."""
        from woof.hex.kernel_pack import read_built, same_binding
        stat = path.stat()
        # Container filesystems can preserve size and timestamps across
        # edits. Reuse verified rows only when the pack bytes still agree.
        memo = (str(path), stat.st_size, stat.st_mtime_ns, _pack_digest(path, stat), json.dumps(measured, sort_keys=True))
        rows = _PACKS.get(memo)
        if rows is None:
            built, rows = read_built(path, measured, match=same_binding)
            _PACKS[memo] = rows
            _PACK_BUILT[memo] = built
        return memo, rows

    def _read_headers(self, memo, measured, rows):
        """Which images serve under the loaded CuPy's headers (:attr:`proven`, :attr:`under_headers`), from one file's."""
        if self.built is None:
            self.built = _PACK_BUILT.get(memo) or {}
            self.proven = self._proven(self.built, measured)
        if self.proven is not None:
            from .cupy_compat import header_key
            self.headers = measured.get("cupy_headers") or header_key()
            self.under_headers |= frozenset(row["source_sha256"] for row in rows
                                            if self.headers and row.get("cupy_headers") == self.headers)

    def _index(self, rows):
        for row in rows:
            self._by_key.setdefault(row.get("module_key"), []).append(row)
            self._architectures.add(row.get("arch"))

    def holds(self, sm):
        """Whether the pack has images for this card; a machine's second kind of card brings its own file when asked for."""
        if self.reason:
            return False
        if sm in self._architectures:
            return True
        if self._pinned is None or sm in self._pinned[1] or sm not in ARCHITECTURES:
            return False
        with _BRIDGE_LOCK:
            measured, asked = self._pinned
            if sm in asked:
                return sm in self._architectures
            asked.add(sm)
            path = default_pack(measured, sm)
            if path is None:
                return False
            try:
                memo, rows = self._read(path, measured)
            except (OSError, ValueError, TypeError, KeyError, lzma.LZMAError) as error:
                _warn_once(("mismatch", str(path)), f"the prebuilt kernels for {sm} are unreadable ({error})")
                return False
            more = [row for row in rows if row.get("arch") not in self._architectures]
            self._read_headers(memo, measured, more)
            self._index(more)
            self.rows = [*self.rows, *more]
            return sm in self._architectures

    def _join(self, paths, measured):
        """Add the rows of the older cards' files to the pack already read: one machine can hold cards of both."""
        for path in paths:
            other = Pack(path, identity=measured)
            if other.reason:
                continue                     # said once by its own reading; that card's kernels compile
            self.rows = [*self.rows, *other.rows]
            self.under_headers |= other.under_headers
            self.resident_identity = (*self.resident_identity, *other.resident_identity)

    @staticmethod
    def _proven(built, measured):
        """None for a pack built under the loaded CuPy's headers, else what is proven for them (:func:`proven_images`)."""
        key = built.get("cache_key")
        if key is None or key == measured.get("cache_key"):
            return None
        from .cupy_compat import header_key
        loaded = measured.get("cupy_headers") or header_key()
        return None if loaded == key else proven_images(loaded, built.get("nvrtc_package"))

    def recorded(self, source, options):
        """The digest of the source a row must have been built from to serve this request, or None.

        It is the request's own, except under a CuPy whose headers are not the pack's, for a source that reaches one of
        them: then it is the one the wheel's table names, or the request's own where the pack also holds an image made
        with this CuPy's headers, and no row serves any other source."""
        digest = source_hash(source)
        if self.proven is None:
            return digest
        from .cupy_compat import reaches_bundled_header
        if not reaches_bundled_header(source, options):
            return digest
        return self.proven.get(digest) or (digest if digest in self.under_headers else None)

    def _own_headers(self, source, options):
        """Whether only an image made with the loaded CuPy's headers may serve this request (:attr:`under_headers`)."""
        if self.proven is None:
            return False
        from .cupy_compat import reaches_bundled_header
        digest = source_hash(source)
        return digest not in self.proven and digest in self.under_headers and reaches_bundled_header(source, options)

    def select(self, module_key, source, options, sm, *, metadata=None):
        if self.reason:
            return None, self.reason
        asked = source_hash(source)
        built_from = self.recorded(source, options)
        if built_from is None:
            return None, "cupy_headers_differ"
        if built_from != asked and str(module_key).endswith(asked):
            module_key = module_key[:-len(asked)] + built_from
        if metadata and (metadata.get("use_bundled_headers") or metadata.get("use_toolkit_headers")):
            exact, why = self._select(module_key, source, built_from, options, sm, metadata)
            if exact is not None or self.proven is None:
                # Under the CuPy the pack was built with nothing is translated. THE BREAKAGE IT PREVENTS (0.7.15 pack
                # build, 21 Dec 2026): the packs are built under CuPy 14.2, which has no add_cupy_include_dirs, and a
                # build reusing a bound pack stopped with AttributeError on the first row gpuwm 3.0.20 asks with these flags.
                return exact, why
            # CuPy 14.3 adds its folders after this point; the packs hold the request as CuPy 14.2 wrote it.
            from .cupy_compat import recorded_options
            options = recorded_options(options, bundled=bool(metadata.get("use_bundled_headers")),
                                       toolkit=bool(metadata.get("use_toolkit_headers")))
            metadata = {key: value for key, value in metadata.items()
                        if key not in ("use_bundled_headers", "use_toolkit_headers")}
            metadata["extra_source"] = ANY_HEADER_TEXT
        return self._select(module_key, source, built_from, options, sm, metadata)

    def _select(self, module_key, source, built_from, options, sm, metadata):
        if not self.holds(sm):
            held = ", ".join(sorted(self._architectures)) or "no architecture"
            _warn_once(("arch", sm), f"the prebuilt kernel pack holds {held}, not this "
                       f"card's {sm}; every CUDA module compiles through NVRTC on first use")
            return None, "architecture_mismatch"
        modules = self._by_key.get(module_key)
        if not modules:
            return None, "module_missing"
        architectures = [r for r in modules if r.get("arch") == sm]
        headers = self.headers if self.under_headers and self._own_headers(source, options) else None
        architectures = [r for r in architectures if r.get("cupy_headers") == headers]
        if not architectures:
            return None, "architecture_mismatch"
        # Shipped rows carry the source digest only (the text is in the recipe
        # catalog); a row that does carry its text must match it too.
        sources = [r for r in architectures if r.get("source_sha256") == built_from
                   and (built_from != source_hash(source) or r.get("source", source) == source)]
        if not sources:
            return None, "source_hash_mismatch"
        portable = portable_options(options)
        compatible_options = [row for row in sources if row.get("options") == portable]
        if not compatible_options:
            wanted = without_toolkit(portable)
            compatible_options = [row for row in sources if without_toolkit(row.get("options") or []) == wanted]
        if not compatible_options:
            return None, "options_mismatch"
        for row in compatible_options:
            request = row.get("compile_request")
            if request == metadata or (metadata and request and metadata.get("extra_source") is ANY_HEADER_TEXT
                                       and {**request, "extra_source": ANY_HEADER_TEXT} == metadata):
                return row, None
        return None, "compile_request_mismatch"

    @staticmethod
    def image(row):
        """The row's verified cubin bytes, or None when they fail their digest."""
        try:
            if "cubin_xz_base64" in row:
                blob = lzma.decompress(base64.b64decode(row["cubin_xz_base64"], validate=True))
            else:
                blob = base64.b64decode(row["cubin_base64"], validate=True)
        except (KeyError, ValueError, lzma.LZMAError):
            return None
        if blob[:4] != b"\x7fELF" or hashlib.sha256(blob).hexdigest() != row.get("cubin_sha256"):
            return None
        return blob

    def load(self, cp, cache_directory, module_key, source, options, sm, *, metadata=None):
        row, reason = self.select(module_key, source, options, sm, metadata=metadata)
        if row is None:
            return None, reason, None
        try:
            if "cubin_xz_base64" in row:
                blob = lzma.decompress(base64.b64decode(row["cubin_xz_base64"], validate=True))
            else:
                blob = base64.b64decode(row["cubin_base64"], validate=True)
            digest = hashlib.sha256(blob).hexdigest()
            if blob[:4] != b"\x7fELF" or digest != row["cubin_sha256"]:
                return None, "cubin_digest_mismatch", None
            root = Path(cache_directory) / "hex-aot"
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
    if (getattr(pack, "built", None) or {}).get("nvrtc_library_sha256") != pack.compiler["nvrtc_library_sha256"]:
        return                       # images of another NVRTC build serve here; its banner is not this library's
    version = pack.compiler["nvrtc"]
    if not compile_platform.nvrtc_build(banner).startswith(f"{version[0]}.{version[1]}."):
        return
    from .compile_contract import build_id_accepted
    if not build_id_accepted(compile_platform.nvrtc_build_id(banner)):
        return
    with _BRIDGE_LOCK:
        original = compile_platform.nvrtc_banner
        cached = getattr(original, "_hex_aot_banners", None)
        if cached is None:
            cached = {}
            def measured_banner():
                library = compile_platform.nvrtc_library()
                if library.get("status") == "resolved":
                    known = cached.get(library["sha256"])
                    if known is not None:
                        return known
                return original()
            measured_banner._hex_aot_banners = cached
            measured_banner.__wrapped__ = original
            compile_platform.nvrtc_banner = measured_banner
        cached[pack.compiler["nvrtc_library_sha256"]] = banner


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
            _bridge(cp, pack)
        finally:
            _install_recorder()


def direct_image(source, options, arch, *, filename="kern.cu"):
    """Serve direct physics compilers from the verified pack, retaining their exact fallback.

    These callers need bytes, including embedded NULs, rather than a RawModule.
    Raw NVRTC calls otherwise bypass both the pack and parallel kernel planning.
    """
    from cupy.cuda import compiler

    arch = str(arch).removeprefix("sm_")
    asked, source, options = source, compiled_text(source, options), effective_options(options)
    key = "nvrtc.direct." + source_hash(source)
    started = time.perf_counter()
    selected = Pack()
    row, reason = selected.select(key, source, options, "sm_" + arch,
                                  metadata=direct_metadata(filename))
    blob = None if row is None else selected.image(row)
    if blob is not None:
        mark("aot", key, time.perf_counter() - started)
        return blob
    blob, _ = compiler.compile_using_nvrtc(asked, options=tuple(options), arch=arch, filename=filename)
    mark("jit", key, time.perf_counter() - started,
         reason="cubin_digest_mismatch" if row is not None else reason)
    return blob


def raw_nvrtc(source, options, arch, filename):
    """The raw NVRTC compile: the unit's own program name and options plus the target, nothing added.

    The one implementation the unit's call (:func:`raw_image`) and the kernel plan's pool workers
    (woof.hex.kernel_compile_worker.raw_compile) both run, so a pool image is the caller's bytes.
    """
    from woof.hip_backend import active,compile_source
    if active():
        return compile_source(source,options,arch,filename=filename)[0]
    from cupy_backends.cuda.libs import nvrtc
    arch = str(arch).removeprefix("sm_")
    program = nvrtc.createProgram(source, filename, (), ())
    try:
        nvrtc.compileProgram(program, tuple(options) + ("--gpu-architecture=sm_" + arch,))
        return nvrtc.getCUBIN(program)
    except Exception as error:
        raise RuntimeError(nvrtc.getProgramLog(program)) from error
    finally:
        nvrtc.destroyProgram(program)


def raw_image(source, options, arch, *, filename):
    """Serve raw NVRTC units without adding CuPy's implicit compiler flags."""
    from .. import kernel_plan, kernel_warm
    arch = str(arch).removeprefix("sm_")
    key = "nvrtc.raw." + source_hash(source)
    started = time.perf_counter()
    # A cold start with no usable pack compiles the shipped raw rows on the kernel plan's pool
    # (kernel_plan._catalog_rows): take that image, or this call compiles as before.
    blob = kernel_plan.raw_planned(source, options, arch, filename)
    if blob is not None:
        mark("warm", key, time.perf_counter() - started, reason="kernel-plan pool")
        return blob
    resolved = False
    def resolve_image():
        nonlocal resolved
        resolved = True
        selected = Pack()
        row, reason = selected.select(key, source, options, "sm_" + arch,
                                      metadata={"route": RAW_ROUTE, "filename": filename})
        blob = None if row is None else selected.image(row)
        if blob is not None:
            mark("aot", key, time.perf_counter() - started)
            return blob
        blob = raw_nvrtc(source, options, arch, filename)
        mark("jit", key, time.perf_counter() - started,
             reason="cubin_digest_mismatch" if row is not None else reason)
        return blob
    blob = kernel_warm.raw_image(source, options, arch, filename, resolve_image)
    if not resolved:
        mark("warm", key, time.perf_counter() - started)
    return blob


def _bridge(cp, pack):
    selected = pack or Pack()
    cache_compiler_banner(selected)
    if not any("compile_request" in row for row in selected.rows):
        return
    from cupy.cuda import compiler
    previous = compiler._compile_with_cache_cuda
    while previous is not None:
        if getattr(previous, "_hex_aot_bridge", False):
            return
        previous = getattr(previous, "__wrapped__", None)
    original = compiler._compile_with_cache_cuda
    def loading(*args, **kwargs):
        bound = _bind_cached(original, args, kwargs)
        source = bound.get("source")
        if not isinstance(source, str):
            return original(*args, **kwargs)
        # This bridge sits outside woof's cached-compiler wrapper. Apply
        # the same numerical boundary before selecting a prebuilt image;
        # otherwise fast runs can load a no-contraction recipe that the
        # ordinary runtime would rewrite before compiling or caching.
        source = compiled_text(source, bound.get("options"))
        options = effective_options(bound.get("options") or ())
        metadata = request_metadata(bound)
        key = "cupy.cache." + source_hash(source)
        arch = bound.get("arch") or _compilation_target(xp=cp)
        sm = str(arch) if str(arch).startswith("sm_") else "sm_" + str(arch)
        started = time.perf_counter()
        module = None
        reason = "unsupported_compile_route"
        disabled = os.environ.get("WOOF_HEX_AOT", "").lower() in ("off", "0", "false", "no")
        if disabled:
            reason = "aot_disabled"
        elif bound.get("log_stream") is not None:
            reason = "compiler_log_requested"
        elif bound.get("cache_in_memory"):
            reason = "memory_only_cache_requested"
        elif (metadata["backend"] == "nvrtc" and not metadata["jitify"]
                and not metadata["to_ltoir"] and not metadata["enable_cooperative_groups"]):
            module, reason, _ = selected.load(
                cp, os.environ.get("CUPY_CACHE_DIR") or tempfile.gettempdir(),
                key, source, options, sm, metadata=metadata)
            if reason == "module_missing":
                reason = "source_hash_not_in_pack"
        if module is not None:
            mark("aot", key, time.perf_counter() - started)
            return module.module
        result = original(*args, **kwargs)
        mark("jit", key, time.perf_counter() - started, reason=reason)
        return result
    loading._hex_aot_bridge = True
    loading.__wrapped__ = original
    compiler._compile_with_cache_cuda = loading
    original_direct = compiler.compile_using_nvrtc
    def direct(*args, **kwargs):
        bound = dict(zip(_DIRECT_FIELDS, args))
        bound.update(kwargs)
        source = bound.get("source")
        if (not isinstance(source, str) or bound.get("name_expressions")
                or bound.get("log_stream") is not None
                or bound.get("jitify") or bound.get("method") is not None
                or os.environ.get("WOOF_HEX_AOT", "").lower() in ("off", "0", "false", "no")):
            return original_direct(*args, **kwargs)
        source = compiled_text(source, bound.get("options"))
        key = "nvrtc.direct." + source_hash(source)
        arch = bound.get("arch") or compiler._get_arch()
        sm = str(arch) if str(arch).startswith("sm_") else "sm_" + str(arch)
        started = time.perf_counter()
        # This lookup precedes the engine cache; include its final WRF
        # controls before an image can bypass that cache entirely.
        row, reason = selected.select(key, source, effective_options(bound.get("options") or ()), sm,
                                      metadata=direct_metadata(bound.get("filename"), bound.get("cache_in_memory", False)))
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
    direct._hex_aot_bridge = True
    direct.__wrapped__ = original_direct
    compiler.compile_using_nvrtc = direct


_RECORDED: dict = {}


def _install_recorder():
    """``WOOF_HEX_AOT_RECORD=<file>``: write every CUDA compile request this run makes.

    The output is what tools/record_hex_aot_recipes.py turns into the shipped
    recipe catalog.  It wraps outside the pack bridge, so served and compiled
    requests are both recorded; it never changes what is compiled or loaded.
    """
    target = os.environ.get("WOOF_HEX_AOT_RECORD")
    if not target:
        return
    from cupy.cuda import compiler
    if getattr(compiler._compile_with_cache_cuda, "_hex_aot_recorder", False):
        return
    cached, direct = compiler._compile_with_cache_cuda, compiler.compile_using_nvrtc

    def keep(entry):
        _RECORDED[hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()] = entry

    def recording_cached(*args, **kwargs):
        from woof.numerics import effective_options
        bound = _bind_cached(cached, args, kwargs)
        if isinstance(bound.get("source"), str):
            keep({"source": compiled_text(bound["source"], bound.get("options")),
                  "options": list(effective_options(bound.get("options") or ())),
                  **request_metadata(bound)})
        return cached(*args, **kwargs)

    def recording_direct(*args, **kwargs):
        bound = dict(zip(_DIRECT_FIELDS, args))
        bound.update(kwargs)
        if isinstance(bound.get("source"), str) and not bound.get("name_expressions"):
            keep({"source": compiled_text(bound["source"], bound.get("options")),
                  "options": list(effective_options(bound.get("options") or ())),
                  **direct_metadata(bound.get("filename"), bound.get("cache_in_memory", False))})
        return direct(*args, **kwargs)

    for wrapper, original in ((recording_cached, cached), (recording_direct, direct)):
        wrapper._hex_aot_recorder = True
        wrapper.__wrapped__ = original
    compiler._compile_with_cache_cuda = recording_cached
    compiler.compile_using_nvrtc = recording_direct

    def save():
        try:
            identity = compiler_identity()
        except Exception:
            identity = {}
        save_record(target, identity, _RECORDED)
    import atexit
    atexit.register(save)


def save_record(target, identity, recorded: dict) -> None:
    """Add this process's recorded requests to the record file, keeping what other processes of the run wrote there.

    THE BREAKAGE IT PREVENTS (21 Dec 2026): every process of a run writes the one file at its exit -- a door's stages, an
    ensemble's member groups and the door around them -- and each used to replace it, so the last process to end decided
    the record and the kernels of the others (a lone ensemble member's compact layout, written before the door ended)
    never reached the catalogue.  Rows are keyed as the recorder keys them; a lock keeps two exits from interleaving.
    """
    from woof.hex.kernel_pack import SCHEMA, _load, write
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:          # no flock on this host: one writer at a time is the caller's to keep
        fcntl = None
    with open(f"{path}.lock", "a", encoding="utf-8") as held:
        if fcntl is not None:
            fcntl.flock(held, fcntl.LOCK_EX)
        rows = dict(recorded)
        try:
            document = _load(path) if path.is_file() else None
        except (OSError, ValueError):
            document = None
        if isinstance(document, dict) and document.get("schema") == SCHEMA:
            for entry in document.get("entries") or []:
                arguments = entry.get("arguments") if isinstance(entry, dict) else None
                if isinstance(arguments, dict):
                    rows.setdefault(hashlib.sha256(json.dumps(arguments, sort_keys=True).encode()).hexdigest(), arguments)
        write(path, identity, list(rows.values()))


def mark(source, module_key, seconds, *, reason=None):
    from woof.hex.time_ledger import emit
    attrs = {"mark": "kernel.load", "source": source, "count": 1, "seconds": seconds,
             "module_key": module_key}
    if reason:
        attrs["reason"] = reason
    emit("forecast.construct", attrs=attrs)

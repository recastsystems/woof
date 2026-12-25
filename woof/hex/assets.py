"""Pinned on-demand assets, independent of package-data kernel packs.

Only the installed manifest supplies pins. Offline directories and mirrors supply
bytes, verified before atomic publication under a per-asset process lock.
Run ``python -m woof.hex.assets pin --from DIR`` to regenerate the manifest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time

SCHEMA = 'gpuwm-hex.on-demand-assets/v1'
PINS = Path(__file__).resolve().parent / 'data/on-demand-assets.json'
FROM_ENV = 'WOOF_HEX_ASSETS_FROM'
URL_ENV = 'WOOF_HEX_ASSETS_URL'
FIRST_USE_ENV = 'WOOF_HEX_ASSETS_FIRST_USE'
#: Read-only asset directories (os.pathsep list) searched after the run's own cache: a box image stages packs there.
SYSTEM_ENV = 'WOOF_HEX_SYSTEM_ASSETS'
SYSTEM_DEFAULT = '/opt/gpuwm-hex/assets'
_VERIFIED = set()
_ATTEMPTS = {}
_RUNTIME_LOCK = threading.RLock()
_INSPECTION = ContextVar('hex_assets_inspection', default=False)


class AssetError(ValueError):
    """An asset is missing or differs from its installed pin."""


def load_pins():
    pins = json.loads(PINS.read_text())
    if pins.get('schema') != SCHEMA or not isinstance(pins.get('assets'), dict):
        raise AssetError(f'{PINS}: expected {SCHEMA}')
    for name, row in with_parts(pins)['assets'].items():
        if (not name or Path(name).name != name or name in ('.', '..') or '\\' in name
                or not isinstance(row.get('bytes'), int) or row['bytes'] < 0
                or len(row.get('sha256', '')) != 64
                or any(c not in '0123456789abcdef' for c in row['sha256'])):
            raise AssetError(f'{PINS}: invalid pin for {name!r}')
    return pins


def with_parts(pins):
    """The pins with each pack's per-card files (``parts``) as assets of their own, beside the whole packs."""
    rows = dict(pins['assets'])
    for name, row in pins['assets'].items():
        for arch, part in (row.get('parts') or {}).items():
            shared = {key: row[key] for key in ('kind', 'select', 'compiler', 'release_tag') if key in row}
            rows[part.get('name') or ''] = {**shared, **part, 'part_of': name, 'arch': arch}
    return {**pins, 'assets': rows}


def card_architecture():
    """``sm_NNN`` of the card this process runs on, or None."""
    try:
        import cupy
        if cupy.cuda.runtime.is_hip:
            return None
        return 'sm_' + str(cupy.cuda.Device().compute_capability)
    except Exception:  # noqa: BLE001
        return None


def user_cache_home(environ=None):
    """``$XDG_CACHE_HOME/gpuwm-hex``, else ``~/.cache/gpuwm-hex``; an empty ``XDG_CACHE_HOME`` counts as unset.

    The per-user folder every woof hex cache sits under when nothing names another place.  Every cache
    path in the package is built from this function or from :func:`hex_cache_root`, so a run with
    ``XDG_CACHE_HOME`` pointed at a larger disk puts nothing in the home folder.
    """
    environ = os.environ if environ is None else environ
    base = environ.get('XDG_CACHE_HOME')
    return (Path(base).expanduser() if base else Path.home() / '.cache') / 'woof hex'


def hex_cache_root(environ=None):
    """``$WOOF_HEX_CACHE_ROOT``, else ``$XDG_CACHE_HOME/gpuwm-hex``, else ``~/.cache/gpuwm-hex``."""
    environ = os.environ if environ is None else environ
    declared = environ.get('WOOF_HEX_CACHE_ROOT')
    return Path(declared).expanduser() if declared else user_cache_home(environ)


def cache_root(cache=None):
    """Explicit --cache, prep cache root, or the per-user default when off."""
    if cache is not None:
        return Path(cache).expanduser()
    from .prep_cache import cache_root as prep_root
    root = prep_root()
    if root is not None:
        return root
    return hex_cache_root()


def asset_path(name, row, cache=None):
    return cache_root(cache) / 'assets' / row['sha256'] / name


def verify(path, row, *, memoise=False):
    path = Path(path)
    try:
        stat = path.stat()
        key = (str(path.resolve()), row['sha256'], row['bytes'], stat.st_size,
               stat.st_mtime_ns, stat.st_ctime_ns)
        if memoise and key in _VERIFIED:
            return path
        if not path.is_file() or stat.st_size != row['bytes']:
            raise AssetError(f'{path}: bytes mismatch (expected {row["bytes"]}, got {stat.st_size})')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != row['sha256']:
            raise AssetError(f'{path}: sha256 mismatch (expected {row["sha256"]}, got {digest})')
        # A version changed within RACY_SECONDS is never remembered, nor one that changed while it was read:
        # ctime comes from a coarse clock, so a same-size rewrite inside one tick keeps every key field equal
        # (test_private_checkout_only_accepts_pin, hex 0.5.0 sealing pass reruns, 2026-11-02).
        from .file_digest import RACY_SECONDS

        def _version(status):
            return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns
        settled = (time.time_ns() - max(stat.st_mtime_ns, stat.st_ctime_ns) >= RACY_SECONDS * 1e9 and
                   _version(path.stat()) == _version(stat))
    except OSError as error:
        raise AssetError(f'{path}: {error}') from error
    if memoise and settled:
        _VERIFIED.add(key)
    return path


@contextmanager
def _lock(path):
    from .file_lock import held
    with held(path):
        yield


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.partial-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(json.dumps(value, indent=2, sort_keys=True) + '\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def asset_url(name, pins):
    release = pins['release_assets']
    # A pack added after its siblings' asset release names its own release.
    tag = (pins.get('assets', {}).get(name) or {}).get('release_tag') or release['tag']
    base = os.environ.get(URL_ENV) or (
        f'https://github.com/{release["repository"]}/releases/download/{tag}')
    return base.rstrip('/') + '/' + name


def _download(name, row, source, origin, destination):
    """The asset's bytes at ``destination``, checked.  Bytes that arrived stay there when the connection drops."""
    if source is not None:
        with Path(destination).open('wb') as dst, (Path(source) / name).open('rb') as src:
            shutil.copyfileobj(src, dst, 1 << 20)
    else:
        _arrive(name, row, origin['url'], Path(destination))
    verify(destination, row)


def _arrive(name, row, url, partial, ready=None):
    """``url``'s bytes in ``partial``, going on from the ones already there, with a line on how it goes."""
    from .pinned_fetch import Progress, fetch_resumable
    have = partial.stat().st_size if partial.is_file() else 0
    fetch_resumable(url, partial, row['bytes'], ready=ready,
                    progress=Progress(f'woof hex: {name}', row['bytes'], have=have))


def _downloaded(name, row, url, cache):
    """The checked bytes of ``name`` in the cache's download folder, or None when another process published it.

    One process fetches a file and the others wait for it.  A fetch that is stopped, or whose connection drops, keeps
    what came, and the next one goes on from there.  Nothing is made in the cache before the server answers."""
    partial = cache_root(cache) / 'assets' / '.download' / row['sha256'] / name
    if partial.is_file():
        print(f'woof hex: {name}: {fetch_size(partial.stat().st_size)} of it are here from an earlier download',
              file=sys.stderr, flush=True)
    published = []
    with ExitStack() as stack:
        def ready():
            stack.enter_context(_lock(partial.with_name('.lock')))
            try:
                published.append(verify(asset_path(name, row, cache), row, memoise=True))
            except AssetError:
                return False
            return True
        if partial.is_file() and partial.stat().st_size == row['bytes']:
            ready()                          # whole already: only the move into place was missed
        else:
            _arrive(name, row, url, partial, ready)
        if published:
            return None
        try:
            verify(partial, row)
            target = asset_path(name, row, cache)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(partial, target)
        except AssetError:
            partial.unlink(missing_ok=True)
            raise
        return target


def fetch_size(count):
    """A download's size as a user reads it: whole MB from 1 MB up (decimal, as the pages give sizes)."""
    from .pinned_fetch import size_words
    return size_words(count)


def fetch_one(name, pins, *, cache=None, from_directory=None):
    """Fetch one pinned file and receipt; writers of other assets run in parallel."""
    started = time.perf_counter()
    row = pins['assets'][name]
    target = asset_path(name, row, cache)
    source = from_directory if from_directory is not None else os.environ.get(FROM_ENV)
    origin = {'source_dir': str(Path(source).resolve())} if source is not None else {'url': asset_url(name, pins)}
    receipt_path = cache_root(cache) / 'assets/receipts' / (name + '.json')

    def published():
        try:
            verify(target, row, memoise=True)
            return True
        except AssetError:
            return False

    fresh = False
    if not published():
        if source is None:
            # THE BREAKAGE THIS PREVENTS (0.6.0, a fresh install from the published files): a first forecast
            # fetched its 221 MB kernel pack for 20 s with nothing in the terminal, while the physics
            # tables beside it announced theirs. One line, before the bytes move.
            print(f'woof hex: fetching {name} ({fetch_size(row["bytes"])}, once) from {origin["url"]}',
                  file=sys.stderr, flush=True)
            fresh = _downloaded(name, row, origin['url'], cache) is not None
        else:
            # A folder that lacks the file, or holds other bytes, must not create even a lock in the cache.
            with tempfile.TemporaryDirectory(prefix='hex-assets-') as staging:
                prepared = Path(staging) / name
                _download(name, row, source, origin, prepared)
                with _lock(target.parent / '.fetch.lock'):
                    if not published():
                        fresh = True
                        fd, temporary = tempfile.mkstemp(prefix='.partial-', dir=target.parent)
                        try:
                            with os.fdopen(fd, 'wb') as dst, prepared.open('rb') as src:
                                shutil.copyfileobj(src, dst, 1 << 20)
                            verify(temporary, row)
                            os.replace(temporary, target)
                        finally:
                            Path(temporary).unlink(missing_ok=True)
        verify(target, row, memoise=True)
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() and not fresh else None
    if receipt is None:
        receipt = {**origin, 'bytes': row['bytes'], 'sha256': row['sha256'],
                   'fetched_utc': datetime.now(timezone.utc).isoformat(),
                   'wall_s': time.perf_counter() - started}
        _atomic_json(receipt_path, receipt)
    return {'name': name, 'path': str(target), 'status': 'staged', **receipt}


@contextmanager
def inspection_only():
    """Resolve staged bytes without copying, fetching or warning."""
    token = _INSPECTION.set(True)
    try:
        yield
    finally:
        _INSPECTION.reset(token)


def is_inspection():
    # Respect the supported engine's inspection scope without importing it.
    bridges = sys.modules.get('woof.bridges')
    return _INSPECTION.get() or bool(getattr(bridges, '_INSPECTION_ONLY', False))


def box_asset(name, row):
    """A verified copy of a pinned asset the box already holds outside this run's cache, else None.

    THE BREAKAGE THIS ENDS (an RTX 5090 host and eight-card system, 2026-10-29): packs staged once on a box (the default cache,
    or baked into its image) were invisible to a run with its own cache root, which then fetched an
    unpublished tag, got a 404 and compiled every kernel through NVRTC.  Searched: the image directories
    (WOOF_HEX_SYSTEM_ASSETS, default /opt/gpuwm-hex/assets) and the box's default cache.  Each holds
    ``<sha256>/<name>`` or ``<name>``; only bytes matching the installed pin are used.
    """
    declared = os.environ.get(SYSTEM_ENV)
    directories = [Path(part).expanduser() for part in (declared.split(os.pathsep) if declared is not None
                                                         else [SYSTEM_DEFAULT]) if part]
    directories.append(user_cache_home() / 'prep' / 'assets')
    for directory in directories:
        for candidate in (directory / row['sha256'] / name, directory / name):
            if candidate.is_file():
                try:
                    return verify(candidate, row, memoise=True)
                except AssetError:
                    continue
    return None


def checkout_asset(name):
    # <checkout>/tree/src/hexcore -> <checkout>/tree/release-assets/kernel-packs.
    package = Path(__file__).resolve().parent
    for parent in package.parents:
        path = parent / 'release-assets/kernel-packs' / name
        if path.is_file():
            return path
    return None


def _packs(pins, major, card=None):
    """The pinned kernel packs of one CUDA major: the packs of the current cards, or ``card``'s own files."""
    return [(n, r) for n, r in pins['assets'].items()
            if r.get('kind') == 'kernel-pack' and r.get('select', {}).get('nvrtc_major') == major
            and r['select'].get('architecture') == card]


def compatible_pack(identity, pins=None, card=None):
    """The pinned kernel pack for this install: ``(name, row, None)``, else ``(None, None, reason)``.

    ``card`` (``sm_86``) asks for the file of one older card family (aot.OLDER_ARCHITECTURES).

    One rule for the runtime (``resolve_pack``) and for ``woof hex doctor``: the pack of the installed CUDA major, and
    the newest pack where the installed major is newer than every pack, whatever the NVRTC release is.  Finished images
    do not need the compiler that made them (:data:`woof.hex.kernel_pack.BINDING_KEYS`).  THE BREAKAGES THIS ENDS: each
    NVRTC release after a pack was built (13.5.37 on 4 Nov 2026, 13.4.59, 13.5.79 on 7 Dec 2026) matched no pack, and a
    fresh install compiled every kernel before its first step.  Where a major has several packs, the exact build is
    taken first, then the newest one that is not newer than the installed NVRTC, then the oldest.
    """
    pins = load_pins() if pins is None else pins
    version = tuple(identity.get('nvrtc') or ())
    major = version[0] if version else None
    majors = sorted({r['select']['nvrtc_major'] for r in pins['assets'].values()
                     if r.get('kind') == 'kernel-pack' and r.get('select', {}).get('nvrtc_major') is not None
                     and r['select'].get('architecture') == card})
    if major is not None and majors and major > majors[-1]:
        major = majors[-1]
    candidates = _packs(pins, major, card)
    if not candidates:
        return None, None, (f'no kernel-pack pin for loaded NVRTC major {major}' if card is None else
                            f'this release has no kernel file for {card} cards under CUDA {major}')
    from woof.hex.kernel_pack import BINDING_KEYS, same_binding
    compatible = [(n, r) for n, r in candidates if same_binding(r.get('compiler'), identity)]
    if not compatible:
        built = candidates[0][1].get('compiler', {})
        changed = [f'{key} is {identity.get(key)!r}, the pack has {built.get(key)!r}' for key in BINDING_KEYS
                   if identity.get(key) != built.get(key)]
        return None, None, (f'CuPy is set to compile other code than the kernel packs hold ({"; ".join(changed)}); '
                            'unset CUPY_CUDA_COMPILE_WITH_DEBUG and the CUPY_COMPILE_WITH_* variables to use them')

    def order(item):
        compiler = item[1].get('compiler', {})
        built = tuple(compiler.get('nvrtc') or ())
        exact = compiler.get('nvrtc_library_sha256') == identity.get('nvrtc_library_sha256')
        return (exact, built <= version, built if built <= version else tuple(-part for part in built))
    name, row = max(compatible, key=order)
    return name, row, None


def pinned_compilers(candidates):
    """'13.4 (nvidia-cuda-nvrtc==13.4.92)' for each pinned pack, newest NVRTC first."""
    rows = {(tuple(r.get('compiler', {}).get('nvrtc', ())), str(r.get('compiler', {}).get('nvrtc_package')))
            for _, r in candidates}
    return ['.'.join(str(p) for p in version) + f' ({package})' for version, package in sorted(rows, reverse=True)]


def earlier_pins(name, pins):
    """The same pins with one pack's row replaced by the published pack it succeeds, or None when it names none.

    THE BREAKAGE IT PREVENTS: a wheel that reaches its users before its own packs are uploaded finds none under its
    tag, and every first run compiles every kernel. The pack before it was built by the same compiler and holds all but
    the kernels that changed since.
    """
    row = pins['assets'][name]
    earlier = row.get('earlier')
    if not earlier:
        return None
    kept = {key: value for key, value in row.items() if key not in ('earlier', 'parts')}
    return {**pins, 'assets': {**pins['assets'], name: {**kept, **earlier}}}


def no_images_line(arch, row):
    """What a card no pack was built for is told: nothing is fetched for it."""
    return f'no prebuilt kernels for this card\'s {arch} (the packs hold {", ".join(sorted(row["parts"]))})'


def resolve_pack(identity, card=None):
    """Return (verified path, None), or (None, a concrete compile-path reason).

    The pack this package pins, and when it cannot be had, the published one it succeeds (:func:`earlier_pins`).
    ``card`` (``sm_NNN``) asks for that card's kernels only.  An older card family (aot.OLDER_ARCHITECTURES) has files
    of its own; a pack of the current ones, pinned with ``parts``, is one file for each card, a quarter of the whole, and
    a whole pack that is already on the machine is used before either is fetched."""
    from .cuda_backend.aot import OLDER_ARCHITECTURES
    older, arch = (card, None) if card in OLDER_ARCHITECTURES else (None, card)
    try:
        pins = load_pins()
        name, _, mismatch = compatible_pack(identity, pins, older)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, f'asset pins unavailable: {error}'
    if name is None:
        return None, mismatch
    path, reason = _resolve_for(name, pins, arch)
    if path is None and not (reason or '').startswith('no prebuilt kernels for'):
        before = earlier_pins(name, pins)
        if before is not None:
            path, _ = _resolve_for(name, before, arch)
    return (path, None) if path is not None else (None, reason)


def _resolve_for(name, pins, arch):
    """One card's file of the pack where it is pinned that way and the whole pack is not here already."""
    row = pins['assets'][name]
    parts = row.get('parts')
    if not parts or arch is None:   # no card named: the whole pack serves whichever is asked for
        return _resolve_named(name, pins)
    whole, _ = _at_hand(name, row)
    if whole is not None:
        return whole, None
    if arch not in parts:
        return None, no_images_line(arch, row)
    return _resolve_named(parts[arch]['name'], with_parts(pins))


def by_card(identity):
    """Whether this compiler's pack comes as one file for each card, with no whole one on the machine."""
    try:
        pins = load_pins()
        name, row, _ = compatible_pack(identity, pins)
        return bool(name and row.get('parts') and _at_hand(name, row)[0] is None)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _at_hand(name, row):
    """(the asset's verified bytes on this machine, None), else (None, why): the cache, the box's folders, a checkout."""
    reason = 'not staged'
    target = asset_path(name, row)
    if target.exists():
        try:
            return verify(target, row, memoise=True), None
        except AssetError as error:
            reason = str(error)
    held = box_asset(name, row)
    if held is not None:
        return held, None
    local = checkout_asset(name)
    if local is not None:
        try:
            return verify(local, row, memoise=True), None
        except AssetError as error:
            reason = str(error)
    return None, reason


def _resolve_named(name, pins):
    with _RUNTIME_LOCK:
        try:
            row = pins['assets'][name]
            path, reason = _at_hand(name, row)
            if path is not None:
                return path, None
            if is_inspection():
                return None, 'inspection only; no fetch'
            key = (name, row['sha256'])
            if key in _ATTEMPTS:
                return None, _ATTEMPTS[key]
            source = os.environ.get(FROM_ENV)
            if source is None and os.environ.get(FIRST_USE_ENV, '').lower() == 'off':
                return None, f'{reason}; first-use off ({FIRST_USE_ENV}=off)'
            # Remember the attempt before I/O, including an offline copy failure.
            _ATTEMPTS[key] = reason
            try:
                result = fetch_one(name, pins, from_directory=source)
                return Path(result['path']), None
            except (OSError, ValueError, http.client.HTTPException) as error:
                reason = f'{name}: {"offline source" if source is not None else "fetch unavailable (offline or network failure)"}: {error}'
                _ATTEMPTS[key] = reason
                return None, reason
        except (OSError, ValueError, KeyError, TypeError) as error:
            return None, f'asset pins unavailable: {error}'


def staged_rows(pins=None, cache=None):
    """Inspect every pin without network or mutation, always rechecking bytes."""
    pins = load_pins() if pins is None else pins
    rows = []
    for name, row in pins['assets'].items():
        path = asset_path(name, row, cache)
        source = os.environ.get(FROM_ENV)
        if not path.exists() and source is not None:
            path = Path(source).expanduser() / name
        result = {'name': name, **row, 'path': str(path)}
        cards = _staged_parts(name, pins, cache)
        if not path.exists() and cards:
            arch, part, error = cards[0]
            result.update(path=str(part), sha256=row['parts'][arch]['sha256'], bytes=row['parts'][arch]['bytes'])
            if error is None:
                held = ', '.join(sorted(card for card, _, bad in cards if bad is None))
                result.update(status='staged', detail=f'staged for {held}; sha256 {result["sha256"][:12]}; {part}')
            else:
                result.update(status='invalid', detail=f'{error}; run `woof hex fetch-assets`')
        elif not path.exists():
            result.update(status='on demand', detail=f'on demand; fetched on first use; stage with `woof hex fetch-assets --only {name}`')
        else:
            try:
                verify(path, row)
                result.update(status='staged', detail=f'staged; sha256 {row["sha256"][:12]}; {path}')
            except AssetError as error:
                result.update(status='invalid', detail=f'{error}; run `woof hex fetch-assets`')
        rows.append(result)
    return rows


def _staged_parts(name, pins, cache):
    """``(sm_NNN, path, None or what is wrong with it)`` for each of a pack's per-card files here, a damaged one first."""
    found = []
    for arch, part in (pins['assets'][name].get('parts') or {}).items():
        source = os.environ.get(FROM_ENV)
        for path in (asset_path(part['name'], part, cache),
                     *([Path(source).expanduser() / part['name']] if source is not None else [])):
            if path.exists():
                try:
                    verify(path, part)
                    found.append((arch, path, None))
                except AssetError as error:
                    found.append((arch, path, str(error)))
                break
    return sorted(found, key=lambda row: (row[2] is None, row[0]))


def wanted_assets(pins, *, only=None, everything=False):
    """The files ``fetch-assets`` fetches: the kernels of the installed CUDA compiler for the cards here.

    THE BREAKAGE THIS ENDS (woof hex 0.7.13): the plain command fetched all six packs, 1.4 GB, where one serves an
    install.  ``only`` names packs (or one card's file) and ``everything`` takes every pack whole."""
    known = with_parts(pins)['assets']
    unknown = set(only or ()) - known.keys()
    if unknown:
        raise AssetError('unknown assets: ' + ', '.join(sorted(unknown)))
    if everything:
        return list(only or pins['assets'])
    if only:
        names = list(only)
    else:
        names = used_here(pins)
    from .cards import installed_architectures
    wanted = []
    for name in names:
        parts = pins['assets'].get(name, {}).get('parts') or {}
        cards = [arch for arch in installed_architectures() if arch in parts]
        wanted += [parts[arch]['name'] for arch in cards] or [name]
    return list(dict.fromkeys(wanted))


def used_here(pins):
    """The pinned kernel files the compiler and the cards of this machine use.

    THE BREAKAGE (0.7.13): `woof hex fetch-assets` fetched the packs of six compilers, 1.4 GB, for a machine that uses
    one of them."""
    from .cards import installed_architectures
    from .cuda_backend.aot import OLDER_ARCHITECTURES, compiler_identity
    try:
        identity = compiler_identity()
    except Exception as error:  # noqa: BLE001 - CuPy or NVRTC missing: nothing can be chosen
        raise AssetError(f'the CUDA compiler of this installation cannot be read ({type(error).__name__}: {error}); '
                         'install the GPU extra (pip install "recast-woof[gpu]"), or name the files with --only or --all') from error
    cards = {sm if sm in OLDER_ARCHITECTURES else None for sm in installed_architectures()} or {None}
    found = [compatible_pack(identity, pins, card) for card in cards]
    names = [name for name, _, _ in found if name is not None]
    if not names:
        raise AssetError(next(reason for _, _, reason in found))
    return names


def run_fetch(arguments):
    try:
        pins = load_pins()
        if arguments.list:
            wanted_assets(pins, only=arguments.only, everything=True)
            results = [r for r in staged_rows(pins, arguments.cache)
                       if not arguments.only or r['name'] in arguments.only
                       or any(part['name'] in arguments.only for part in (r.get('parts') or {}).values())]
        else:
            names = wanted_assets(pins, only=arguments.only, everything=arguments.all)

            def fetch(name):
                # Each file stands for itself: one that cannot be had leaves the others in the cache.
                failed = None
                part_of = with_parts(pins)['assets'][name].get('part_of')
                before = earlier_pins(part_of or name, pins)
                for wanted, held in ((name, with_parts(pins)),
                                     (part_of or name, before and with_parts(before))):
                    if held is None:
                        continue
                    try:
                        return fetch_one(wanted, held, cache=arguments.cache, from_directory=arguments.from_directory)
                    except (OSError, ValueError, http.client.HTTPException) as error:
                        failed = failed or {'name': name, 'status': 'failed', 'detail': str(error)}
                return failed
            with ThreadPoolExecutor(max_workers=min(8, max(2, len(names)))) as pool:
                results = list(pool.map(fetch, names))
        if arguments.json:
            print(json.dumps({'schema': SCHEMA, 'assets': results}, indent=2, sort_keys=True))
        else:
            for row in results:
                if row['status'] == 'failed':
                    print(f'{row["name"]}: failed: {row["detail"]}', file=sys.stderr)
                elif arguments.list:
                    print(f'{row["name"]} {row["bytes"]} B {row["sha256"][:12]} {row["detail"]}')
                else:
                    print(f'{row["name"]} {row["bytes"]} B {row["sha256"][:12]} '
                          f'{row.get("source_dir", row.get("url"))} {row["wall_s"]:.3f} s')
        return int(any(r['status'] in ('failed', 'invalid') for r in results))
    except (OSError, ValueError, KeyError) as error:
        print(f'woof hex fetch-assets: {error}', file=sys.stderr)
        return 1


def add_fetch_assets_parser(commands):
    parser = commands.add_parser('fetch-assets', help='stage verified on-demand assets from the release or an offline directory')
    parser.add_argument('--from', dest='from_directory', type=Path, metavar='DIR', help='offline source of bytes; pins come from this installation')
    parser.add_argument('--cache', type=Path, metavar='DIR', help='cache root (assets are stored under DIR/assets)')
    parser.add_argument('--only', nargs='+', metavar='NAME', help='fetch these pinned files (default: the kernels of this machine\'s compiler and cards)')
    parser.add_argument('--all', action='store_true', help='fetch every pinned file, for other compilers and cards too')
    parser.add_argument('--list', action='store_true', help='show pins and staged state without fetching')
    parser.add_argument('--json', action='store_true', help='emit the results as JSON')
    parser.set_defaults(handler=run_fetch)
    return parser


def split_pack(name, data):
    """One pack for each card out of a whole one: ``{sm_NNN: (file name, bytes)}``, the entries unchanged.

    THE BREAKAGE THIS ENDS (woof hex 0.7.13): a new install downloaded the kernels of four kinds of card, 235 MB, to
    run on one of them."""
    document = json.loads(data)
    cards = {}
    for entry in document.get('entries') or ():
        arch = entry.get('arguments', {}).get('arch') if isinstance(entry, dict) else None
        if not arch:
            return {}   # an entry that names no card: the pack stays whole
        cards.setdefault(arch, []).append(entry)
    stem = name.removesuffix('.json')
    return {arch: (f'{stem}.{arch}.json',
                   (json.dumps({**document, 'entries': entries}, sort_keys=True) + '\n').encode())
            for arch, entries in sorted(cards.items())}


def pin(arguments):
    """Pin every ``kernel-pack-cuda<N>[.<minor>[.<patch>]][-sm_<NN>].json`` in the directory, and write and pin the
    per-card files (``.sm_<NNN>.json``) of the packs that hold several cards.

    One pack of a CUDA major serves every NVRTC of it (:func:`compatible_pack`).  A file of one older card family
    (aot.OLDER_ARCHITECTURES) carries its name; ``--keep-others`` leaves the pins of files the directory
    does not hold, so those files can be built after the main packs.
    """
    from .cuda_backend.aot import OLDER_ARCHITECTURES
    assets = {}
    # What the file being replaced pinned: each pack names the published one it succeeds (earlier_pins).
    before = json.loads(arguments.output.read_text()) if Path(arguments.output).is_file() else {}
    names = sorted(path.name for path in Path(arguments.from_directory).glob('kernel-pack-cuda*.json')
                   if '.sm_' not in path.name)
    for name in names:
        # A minor and a patch level name the compiler the images were made with.
        match = re.fullmatch(r'kernel-pack-cuda(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-(sm_\d+))?\.json', name)
        if match is None:
            raise AssetError(f'{name}: not a kernel-pack-cuda<N>[.<minor>[.<patch>]][-sm_<NN>].json name')
        major = int(match.group(1))
        data = (arguments.from_directory / name).read_bytes()
        document = json.loads(data)
        compiler = document['compiler']
        card = match.group(4)
        held = {entry['arguments'].get('arch') for entry in document.get('entries', ()) if isinstance(entry, dict)}
        if held != {card} if card else held & set(OLDER_ARCHITECTURES):
            raise AssetError(f'{name}: holds images for {", ".join(sorted(map(str, held)))}, not what its name says')
        if compiler['nvrtc'][0] != major or len(compiler) != 9:
            raise AssetError(f'{name}: expected the CUDA {major} nine-key compiler identity')
        if match.group(2) is not None and compiler['nvrtc'][1] != int(match.group(2)):
            raise AssetError(f'{name}: built with NVRTC {compiler["nvrtc"]}, not {major}.{match.group(2)}')
        if match.group(3) is not None and not str(compiler.get('nvrtc_package') or '').endswith(
                f'=={major}.{match.group(2)}.{match.group(3)}'):
            raise AssetError(f'{name}: built with {compiler.get("nvrtc_package")}, not '
                             f'{major}.{match.group(2)}.{match.group(3)}')
        assets[name] = {'kind': 'kernel-pack', 'bytes': len(data),
                        'sha256': hashlib.sha256(data).hexdigest(),
                        'select': {'nvrtc_major': major, **({'architecture': card} if card else {})},
                        'compiler': compiler}
        parts = {}
        for arch, (part, text) in split_pack(name, data).items() if card is None else ():
            (Path(arguments.from_directory) / part).write_bytes(text)
            parts[arch] = {'name': part, 'bytes': len(text), 'sha256': hashlib.sha256(text).hexdigest()}
        if parts:
            assets[name]['parts'] = parts
        old = before.get('assets', {}).get(name)
        if old and old['compiler'] == compiler and old['sha256'] == assets[name]['sha256']:
            if old.get('earlier'):
                assets[name]['earlier'] = old['earlier']
        elif old and old['compiler'] == compiler:
            tag = old.get('release_tag') or before['release_assets']['tag']
            # A second build under one tag replaces the first, which nobody has: the published one stays named.
            earlier = old.get('earlier') if tag == arguments.tag else {
                'release_tag': tag, 'bytes': old['bytes'], 'sha256': old['sha256'],
                **({'parts': old['parts']} if old.get('parts') else {})}
            if earlier:
                assets[name]['earlier'] = earlier
    if not assets:
        raise AssetError(f'{arguments.from_directory}: no kernel-pack-cuda*.json files')
    if getattr(arguments, 'keep_others', False):
        if before.get('release_assets', {}).get('tag') != arguments.tag:
            raise AssetError(f'{arguments.output}: pins the packs of {before.get("release_assets", {}).get("tag")}, not '
                             f'{arguments.tag}; pin the main packs under that tag first')
        assets = dict(sorted({**before['assets'], **assets}.items()))
    document = {'schema': SCHEMA,
                'breakage': 'The 169 MB woof hex 0.4.1 wheel exceeds the PyPI 100,000,000 B per-file cap.',
                'release_assets': {'repository': arguments.repository, 'tag': arguments.tag}, 'assets': assets}
    _atomic_json(arguments.output, document)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m woof.hex.assets')
    commands = parser.add_subparsers(required=True)
    add_fetch_assets_parser(commands)
    generator = commands.add_parser('pin', help='regenerate pins from the exact release-asset bytes')
    generator.add_argument('--from', dest='from_directory', required=True, type=Path)
    generator.add_argument('--output', type=Path, default=PINS)
    generator.add_argument('--repository', default='recastsystems/gpuwm-hex')
    generator.add_argument('--tag', default='kernel-packs-v0.4.9')
    generator.add_argument('--keep-others', action='store_true', help='keep the pins of files the directory does not hold')
    generator.set_defaults(handler=pin)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == '__main__':
    raise SystemExit(main())

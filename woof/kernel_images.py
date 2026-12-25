# SPDX-License-Identifier: Apache-2.0
"""Pinned first-run kernel images staged on demand, beside the bridges, from the release's assets.

THE BREAKAGE.  A fresh install compiles every kernel its first runs ask for
that no shipped pack holds.  The four compilers a fresh resolve picks (NVRTC
13.4.92 for ``gpu-cu13``, 13.2.86 for ``gpu-cu13,regional-torch``, 12.9.86 for
``gpu-cu12``, 12.8.93 for ``gpu-cu12,regional-torch-cu12``: PyTorch pins its own) need
about 140 MB of images for the front doors' first runs, and the two kernels
companions sit at PyPI's 100 MB file limit, so the wheels carry a trimmed
``firstrun`` pack per compiler and the PyTorch check's first backward still
compiled for 44 to 51 s against 0.5 s native (3.0.8).

The whole ``firstrun`` pack for each compiler ships as a release asset,
``gpuwm-kernel-images-v<version>-<digest>.json.xz``, pinned (size and SHA-256)
in ``kernel-packs/kernel-image-pins.json`` of the gpuwm-kernels companion,
and is fetched on first use into the CuPy kernel cache folder
(``<CUPY_CACHE_DIR or ~/.cupy/kernel_cache>/gpuwm-kernel-images``), from the
same base as the bridges bundle (``woof.bridge_assets``): the release's
download URL, or ``WOOF_BRIDGE_ASSET_URL_BASE`` (another URL, or a local
folder or ``file://`` URL holding the file, read in place).  It then stands in
for the shipped ``firstrun`` pack of that compiler, under the same identity,
source, option, header-tree and image checks (``woof.kernel_aot.Pack``).

In WOOF the pins and the images are the folded engine's (the gpuwm-kernels companion WOOF pins is the engine's
own), so the release URL is the engine's repository, ``ENGINE_REPOSITORY_URL`` below, never WOOF's: WOOF's
releases carry WOOF's bundles and no kernel images (THE BREAKAGE: the rename pointed it at
``recastsystems/woof/releases/download/v3.0.8/``, which no release has, so every WOOF install answered the fetch
with a 404 and compiled the first run's kernels on the card).  ``WOOF_ENGINE_ASSET_URL_BASE`` (a URL, or a local
folder or ``file://`` URL) names another base for the engine's assets alone, read before
``WOOF_KERNEL_IMAGES_URL_BASE`` and ``WOOF_BRIDGE_ASSET_URL_BASE`` (a mirror of the engine's release, or a folder
holding its files).

Missing, offline, unpublished or not matching its pin: one line says so and
the run uses the shipped images and compiles the rest at first use, as before.
``WOOF_AOT=off`` and an explicit ``WOOF_AOT_PACK`` fetch nothing.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading

PINS_SCHEMA = "gpuwm-kernel-image-pins-v1"
PINS_FILENAME = "kernel-image-pins.json"
CACHE_SUBDIR = "gpuwm-kernel-images"
#: (WOOF) the folded engine's repository, whose release ``kernel-image-pins.json`` names (see the module notes)
ENGINE_REPOSITORY_URL = "https://github.com/recastsystems/arwen"
#: (WOOF) another base for the engine's own release assets, read before the images' and the bridges' bases
ENGINE_ASSET_URL_BASE_ENV = "WOOF_ENGINE_ASSET_URL_BASE"
IMAGE_URL_BASE_ENV = "WOOF_KERNEL_IMAGES_URL_BASE"
FETCH_ENV = "WOOF_KERNEL_IMAGES_FETCH"
OFFLINE_ENV = "WOOF_OFFLINE"
RETRY_SECONDS_ENV = "WOOF_KERNEL_IMAGES_RETRY_SECONDS"
DEFAULT_UNAVAILABLE_TTL_SECONDS = 3600

_LOCK = threading.Lock()
_RESOLVED: dict = {}
_SAID: set = set()


def _say(key, text):
    if key not in _SAID:
        _SAID.add(key)
        print(f"woof: {text}", file=sys.stderr, flush=True)


def pins_path() -> Path:
    from woof.kernel_aot import _default_pack_path
    return _default_pack_path().parent / "kernel-packs" / PINS_FILENAME


def load_pins(path: Path | None = None) -> dict:
    """``{"release": tag or None, "bundles": {identity digest: pin}, "cards": {(identity digest, sm): pin}}``; empty
    when the companion carries none."""
    path = pins_path() if path is None else Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return {"release": None, "bundles": {}, "cards": {}}
    if not isinstance(document, dict) or document.get("schema") != PINS_SCHEMA:
        raise ValueError(f"{path}: not a {PINS_SCHEMA} document")
    bundles, cards = {}, {}
    for row in (*document.get("bundles", ()), *document.get("older_cards", ())):
        if not (isinstance(row.get("filename"), str) and "/" not in row["filename"]
                and isinstance(row.get("bytes"), int) and row["bytes"] > 0
                and isinstance(row.get("sha256"), str) and len(row["sha256"]) == 64
                and isinstance(row.get("identity_sha256"), str)):
            raise ValueError(f"{path}: malformed bundle pin {row!r}")
        if "architecture" in row:
            cards[row["identity_sha256"], row["architecture"]] = row
        else:
            bundles[row["identity_sha256"]] = row
    return {"release": document.get("release"), "bundles": bundles, "cards": cards}


def bundle_pin(identity, pins=None, card=None):
    """The pin of ``identity``'s whole first-run pack: by its compiler binding (woof.kernel_pack.binding), the
    NVRTC build, so CuPy 14.2 and 14.3 installs of one NVRTC fetch the one pack that holds both releases' rows.
    ``card`` (``sm_86``) asks for the file of one older card family (woof.kernel_aot.OLDER_ARCHITECTURES)."""
    from woof.kernel_pack import binding_digest
    pins = load_pins() if pins is None else pins
    key = binding_digest(identity)
    return pins["bundles"].get(key) if card is None else pins["cards"].get((key, card))


def cache_directory() -> Path:
    from woof.kernel_compile_notice import cupy_kernel_cache_dir
    return cupy_kernel_cache_dir() / CACHE_SUBDIR


def _fetch_disabled() -> bool:
    if os.environ.get(FETCH_ENV, "").strip().lower() in ("0", "off", "false", "no"):
        return True
    if os.environ.get(OFFLINE_ENV, "").strip().lower() in ("1", "on", "true", "yes"):
        return True
    return False


def _unavailable_ttl() -> float:
    raw = os.environ.get(RETRY_SECONDS_ENV, "").strip()
    if not raw:
        return float(DEFAULT_UNAVAILABLE_TTL_SECONDS)
    try:
        return max(0.0, float(raw))
    except ValueError:
        return float(DEFAULT_UNAVAILABLE_TTL_SECONDS)


def _unavailable_marker(release, key: str) -> Path:
    tag = (release or "unreleased").replace("/", "_")
    return cache_directory() / f".unavailable-{tag}-{key[:16]}.json"


def _is_negatively_cached(release, key: str, url: str) -> dict | None:
    ttl = _unavailable_ttl()
    if ttl <= 0.0:
        return None
    import time
    marker = _unavailable_marker(release, key)
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("url") != url:
        return None
    if time.time() - float(data.get("recorded_at", 0.0)) > ttl:
        marker.unlink(missing_ok=True)
        return None
    return data


def _record_unavailable(release, key: str, url: str, reason: str) -> None:
    if _unavailable_ttl() <= 0.0:
        return
    import time
    marker = _unavailable_marker(release, key)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({
            "release": release, "identity_sha256": key, "url": url,
            "reason": reason, "recorded_at": time.time(),
        }) + "\n", encoding="utf-8")
    except OSError:
        pass


def _source(pin, release):
    """``(local path or None, URL or None)`` the bundle is read from, checking
    ``WOOF_KERNEL_IMAGES_URL_BASE`` before ``WOOF_BRIDGE_ASSET_URL_BASE``."""
    from woof import bridge_assets
    value = (os.environ.get(ENGINE_ASSET_URL_BASE_ENV, "").strip()
             or os.environ.get(IMAGE_URL_BASE_ENV, "").strip()
             or os.environ.get(bridge_assets.ASSET_URL_BASE_ENV, "").strip())
    if value:
        if value.lower().startswith("file://"):
            from urllib.parse import urlparse
            from urllib.request import url2pathname
            folder = Path(url2pathname(urlparse(value).path))
            return folder / pin["filename"], None
        if "://" not in value:
            return Path(value).expanduser() / pin["filename"], None
        return None, value.rstrip("/") + "/" + pin["filename"]
    if not release:
        return None, None
    return None, f"{ENGINE_REPOSITORY_URL}/releases/download/{release}/{pin['filename']}"


def _verified(path, pin) -> bool:
    from woof import bridge_assets
    try:
        bridge_assets.verify_pinned_file(path, expected_bytes=pin["bytes"],
                                         expected_sha256=pin["sha256"], label=str(path))
    except (OSError, bridge_assets.BridgeAssetError):
        return False
    return True


def on_this_machine(identity, card=None):
    """The verified whole first-run pack for ``identity`` already here (cache or local folder), else None.
    ``card`` as in :func:`bundle_pin`.

    Fetches nothing, prints nothing and leaves :func:`bundle_path`'s memo alone, so a caller can ask before the run
    loads its kernels (the first-run compile notice) without changing what the run then does.
    """
    try:
        pin = bundle_pin(identity, card=card)
    except ValueError:
        return None
    if pin is None:
        return None
    cached = cache_directory() / pin["filename"]
    if cached.is_file() and _verified(cached, pin):
        return cached
    local, _url = _source(pin, None)
    if local is not None and local.is_file() and _verified(local, pin):
        return local
    return None


def outlook(identity, architectures=None):
    """For each card family here, whether a first run finds its kernels ready: one ``{"card", "state", "bytes"}`` each,
    ``state`` being ``here`` (the file is on this machine), ``fetch`` (the first run downloads ``bytes`` once) or
    ``none`` (nothing is made for this card and compiler, so the first run compiles).  Fetches nothing."""
    from woof.cards import installed_architectures
    from woof.kernel_aot import OLDER_ARCHITECTURES
    rows = []
    for sm in installed_architectures() if architectures is None else architectures:
        card = sm if sm in OLDER_ARCHITECTURES else None
        pin = bundle_pin(identity, card=card)
        rows.append({"card": sm, "bytes": pin["bytes"] if pin else 0,
                     "state": "none" if pin is None else "here" if on_this_machine(identity, card) else "fetch"})
    return rows


def card_bundle_path(identity, card):
    """The verified file of an older card's first-run kernels on this machine, fetching it once; else None."""
    return bundle_path(identity, card=card)


def bundle_path(identity, *, fetch=True, pins=None, card=None):
    """The verified whole first-run pack for ``identity`` on this machine, fetching it once; else None.
    ``card`` as in :func:`bundle_pin`."""
    from woof.kernel_pack import binding_digest
    compiler_key = binding_digest(identity)
    key = compiler_key if card is None else f"{card}-{compiler_key}"
    with _LOCK:
        if key in _RESOLVED:
            return _RESOLVED[key]
        try:
            pins = load_pins() if pins is None else pins
        except ValueError as error:
            _say(("pins",), f"the kernel image pins are unreadable ({error}); shipped kernel images only")
            _RESOLVED[key] = None
            return None
        compiler = identity.get('nvrtc_package') or 'NVRTC ' + str(identity.get('nvrtc'))
        pin = bundle_pin(identity, pins, card)
        if pin is None:
            _say(("unpinned", key), f"no whole first-run kernel pack is pinned for {compiler}; the shipped kernel "
                 "images serve and the rest compile at first use" if card is None else
                 f"no ready-made kernels for this card ({card}) with {compiler}; its kernels compile at first use and "
                 "are kept for later runs")
            _RESOLVED[key] = None
            return None
        where = f"{compiler} ({pin['bytes'] / 1e6:.1f} MB, {pin['filename']})"
        cached = cache_directory() / pin["filename"]
        if cached.is_file() and _verified(cached, pin):
            _say(("using", key), f"kernel images for {where}: using the whole first-run pack in {cached.parent}")
            _RESOLVED[key] = cached
            return cached
        local, url = _source(pin, pins["release"])
        remedy = ("; kernels the shipped images do not hold compile at first use. An offline site, or one ahead of "
                  f"this release's published assets, sets WOOF_BRIDGE_ASSET_URL_BASE to a folder holding {pin['filename']}")
        if local is not None:
            if local.is_file() and _verified(local, pin):
                _say(("using", key), f"kernel images for {where}: using the whole first-run pack in {local.parent}")
                _RESOLVED[key] = local
                return local
            _say(("local", key), f"kernel images for {where} are not at {local} or do not match their pin" + remedy)
            _RESOLVED[key] = None
            return None
        if not fetch or url is None:
            if fetch:
                _say(("norelease", key), f"kernel images for {where} were not fetched: the pins name no release"
                     + remedy)
            _RESOLVED[key] = None
            return None
        if _fetch_disabled():
            _say(("offline", key), f"kernel images for {where}: remote fetch disabled ({FETCH_ENV}/{OFFLINE_ENV})"
                 + remedy)
            _RESOLVED[key] = None
            return None
        prior_404 = _is_negatively_cached(pins["release"], key, url)
        if prior_404 is not None:
            _say(("unpub", key),
                 f"kernel images for {where}: release asset {pins['release']} not published at {url} "
                 f"(cached HTTP 404); using shipped images and JIT fallback" + remedy)
            _RESOLVED[key] = None
            return None
        from woof import bridge_assets
        cached.parent.mkdir(parents=True, exist_ok=True)
        partial = cached.with_name(f".{cached.name}.{os.getpid()}.part")
        # One line before the bytes move: on a slow line these minutes passed with nothing in the terminal.
        _say(("fetching", key), f"fetching the ready-made GPU kernels for {compiler}, {pin['bytes'] / 1e6:.0f} MB, once")
        try:
            bridge_assets.download_bundle(url, partial, expected_bytes=pin["bytes"], progress=lambda _text: None)
            if not _verified(partial, pin):
                raise bridge_assets.BridgeAssetError(f"{url} does not match its pin")
            os.replace(partial, cached)
            _unavailable_marker(pins["release"], key).unlink(missing_ok=True)
        except (OSError, bridge_assets.BridgeAssetError) as error:
            partial.unlink(missing_ok=True)
            err_text = str(error)
            if "HTTP 404" in err_text:
                _record_unavailable(pins["release"], key, url, err_text)
            _say(("fetch", key), f"kernel images for {where} could not be fetched ({error})" + remedy)
            _RESOLVED[key] = None
            return None
        _say(("fetched", key), f"fetched kernel images for {where} into {cached.parent}; later runs read them there")
        _RESOLVED[key] = cached
        return cached


__all__ = ["CACHE_SUBDIR", "DEFAULT_UNAVAILABLE_TTL_SECONDS", "FETCH_ENV", "IMAGE_URL_BASE_ENV",
           "OFFLINE_ENV", "PINS_FILENAME", "PINS_SCHEMA", "RETRY_SECONDS_ENV",
           "bundle_path", "bundle_pin", "cache_directory", "load_pins", "on_this_machine", "pins_path"]

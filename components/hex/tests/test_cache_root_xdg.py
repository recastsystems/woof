"""Every woof hex cache folder follows ``XDG_CACHE_HOME``.

THE BREAKAGE THIS PREVENTS (0.7.6 review item 12): ``woof hex init-source`` kept its vertical cache in
``~/.cache/gpuwm-hex/vertical`` with ``XDG_CACHE_HOME`` pointed at a larger disk, because its default read only
``WOOF_HEX_CACHE_ROOT`` and then went straight to the home folder. A 15 km init writes a 24.6 GB artifact there; the
builder's 15 km init stopped on ENOSPC with ``XDG_CACHE_HOME`` redirected. The static, digest, wave-input, KIM-GWD
and gfs_v17 fix-file caches did the same. One resolver (``woof.hex.assets``) now gives every one of them
``WOOF_HEX_CACHE_ROOT``, else ``$XDG_CACHE_HOME/gpuwm-hex``, else ``~/.cache/gpuwm-hex``; a cache that never read
``WOOF_HEX_CACHE_ROOT`` (file digests) still does not, and only gains ``XDG_CACHE_HOME``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from woof.hex import assets


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home, xdg, root = tmp_path / "home", tmp_path / "xdg", tmp_path / "root"
    monkeypatch.setenv("HOME", str(home))
    for name in ("XDG_CACHE_HOME", "WOOF_HEX_CACHE_ROOT", "WOOF_HEX_VERTICAL_CACHE", "WOOF_HEX_STATIC_CACHE",
                 "WOOF_HEX_DIGEST_CACHE", "WOOF_HEX_WAVES_INPUT_CACHE", "WOOF_HEX_PREP_CACHE",
                 "WOOF_HEX_GLOBAL_CACHE", "WOOF_HEX_KERNEL_CACHE_ROOT", "WOOF_HEX_NATIVE_CPU_CACHE"):
        monkeypatch.delenv(name, raising=False)
    return home, xdg, root


def _vertical():
    from woof.hex.init_door import vertical_cache_dir
    return vertical_cache_dir(argparse.Namespace(vertical_artifact=None, vertical_cache=None))


def _static():
    from woof.hex.static_cache import cache_dir
    return cache_dir()


def _digests():
    from woof.hex.file_digest import _cache_dir
    return _cache_dir()


def _waves():
    from woof.hex.wave_prepared import _input_cache_root
    return _input_cache_root()


def _kim():
    from woof.hex.kim_gwd_static import _cache_path
    return _cache_path(Path("x1.163842.grid.nc"), "0" * 64).parent


def _companion():
    from woof.hex.gfs_v17_start import _companion_cache_dir
    return _companion_cache_dir()


def _physics_resources():
    from woof.hex.mpasphys.resources_build import default_cache
    return default_cache()


# (name, the folder under the cache root, whether WOOF_HEX_CACHE_ROOT moves it)
SITES = [
    (_vertical, "vertical", True),
    (_static, "static", True),
    (_waves, "waves-inputs", True),
    (_kim, "kim-gwd", True),
    (_companion, "gfs-v17-start-cache", True),
    (_physics_resources, "physics-resources", True),
    (_digests, "digests", False),
]


@pytest.mark.parametrize("site,leaf,moved_by_root", SITES, ids=[s[1] for s in SITES])
def test_each_cache_lands_under_xdg_cache_home(homes, monkeypatch, site, leaf, moved_by_root):
    home, xdg, root = homes
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert site() == xdg / "woof hex" / leaf


@pytest.mark.parametrize("site,leaf,moved_by_root", SITES, ids=[s[1] for s in SITES])
def test_the_default_without_xdg_is_unchanged(homes, monkeypatch, site, leaf, moved_by_root):
    home, xdg, root = homes
    assert site() == home / ".cache" / "woof hex" / leaf
    monkeypatch.setenv("XDG_CACHE_HOME", "")          # empty counts as unset (XDG base directory rule)
    assert site() == home / ".cache" / "woof hex" / leaf


@pytest.mark.parametrize("site,leaf,moved_by_root", SITES, ids=[s[1] for s in SITES])
def test_the_hex_cache_root_still_comes_first(homes, monkeypatch, site, leaf, moved_by_root):
    home, xdg, root = homes
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(root))
    assert site() == (root / leaf if moved_by_root else xdg / "woof hex" / leaf)


def test_an_explicit_vertical_cache_still_wins(homes, monkeypatch, tmp_path):
    from woof.hex.init_door import vertical_cache_dir
    home, xdg, root = homes
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.setenv("WOOF_HEX_VERTICAL_CACHE", str(tmp_path / "v"))
    assert _vertical() == (tmp_path / "v").absolute()
    assert vertical_cache_dir(argparse.Namespace(vertical_artifact=None, vertical_cache="off")) is None


def test_the_resolver_order(homes, monkeypatch):
    home, xdg, root = homes
    assert assets.hex_cache_root() == home / ".cache" / "woof hex"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert assets.hex_cache_root() == xdg / "woof hex" == assets.user_cache_home()
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(root))
    assert assets.hex_cache_root() == root
    assert assets.user_cache_home() == xdg / "woof hex"
    other = xdg / "other"
    env = {"WOOF_HEX_CACHE_ROOT": "", "XDG_CACHE_HOME": str(other)}
    assert assets.hex_cache_root(env) == other / "woof hex"


def test_no_home_folder_cache_literal_is_left_in_the_package():
    """A new ``Path.home() / ".cache" / "woof hex"`` would put that cache back in the home folder under a redirected
    ``XDG_CACHE_HOME``. The ported RRFS physics files keep their own reads of ``XDG_CACHE_HOME`` (they already honour
    it). The compiled CUDA kernels' default folder (``cuda_backend/runtime.py``, and the two doors that name the same
    folder so a forecast's ranks share it) stays ``~/.cache/gpuwm-hex/cuda``: runtime.py is one of the sources of the
    regional kernel-set digest (``MINTED_KERNEL_SET_SHA256``), which an edit would lapse, closing the limited-area
    lane; ``CUPY_CACHE_DIR`` moves it. They are named here."""
    package = Path(assets.__file__).resolve().parent
    kept = {"assets.py", "bl_mynnedmf_v611.py", "mynn_fast_v611.py", "ruc_lsm_8c9f1a8.py", "sf_mynnsfc_v610.py",
            "driver_rrfs.py", "runtime.py", "forecast_door.py", "samehost_forecast_v841.py"}
    found = []
    for path in sorted(package.rglob("*.py")):
        if path.name in kept:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if ("Path.home()" in code or "_Path.home()" in code) and ".cache" in code and "woof hex" in code:
                found.append(f"{path.relative_to(package)}:{number}: {line.strip()}")
    assert not found, "\n".join(found)

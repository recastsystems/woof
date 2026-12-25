"""Every entry point woof binds in the Rust static-fields library is one the library exports.

THE BREAKAGE THIS PREVENTS (3.0.20 rehearsal, 21 Dec 2026): ``gpuwm_static_source_cells_f32`` was added for HRRR's own
soil types, and a library built before it refused a 3-1 km HRRR nest at its hierarchy stage ("Rust static-fields cannot
read a static source's soil types ... Rebuild"), after the download and the preparation.  The load handshake answers the
same ABI either way, so only the names tell.  The first test reads the Rust source; the second the library this install
loads, so a wheel that carries a library built before the tree fails here instead of in a forecast.
"""
from __future__ import annotations

import ctypes
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "tools" / "rustwx" / "crates" / "static-fields" / "src"


def bound_names() -> set[str]:
    from woof.static import rust_bridge
    return set(rust_bridge.bound_entry_points())


def exported_names() -> set[str]:
    names = set()
    for path in CRATE.rglob("*.rs"):
        names |= set(re.findall(r'extern\s+"C"\s+fn\s+(gpuwm_static_[a-z0-9_]+)', path.read_text(encoding="utf-8")))
    return names


def test_every_name_gpuwm_binds_is_exported_by_the_crate():
    bound, exported = bound_names(), exported_names()
    assert "gpuwm_static_source_cells_f32" in bound and len(exported) > 20
    assert sorted(bound - exported) == []


def test_the_library_this_install_loads_exports_every_bound_name():
    from woof.static import rust_bridge
    try:
        path = rust_bridge.resolve_static_bridge()
    except (FileNotFoundError, OSError) as error:
        pytest.skip(f"no static-fields library on this machine: {error}")
    missing = rust_bridge.missing_entry_points(ctypes.CDLL(str(path)))
    assert missing == [], f"{path} was built before this tree: rebuild tools/rustwx (cargo build --release -p static-fields)"

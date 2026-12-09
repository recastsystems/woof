"""``WOOF_FWD_SPEED_ALL=1``: every switch of docs/regional-fast.md through one door.

THE BREAKAGE THIS PREVENTS
--------------------------
* Two umbrellas with different member lists, or an umbrella that says "every switch" and
  turns on fewer: the page documents exactly the members, both ways, and the one door is
  ``WOOF_FWD_SPEED_ALL``.
* A switch added to the page that the umbrella cannot reach: each member reads
  ``regional_speed.requested_by``, so the umbrella turns it on and a ``0`` keeps it off.
* The umbrella reaching a strict proof run: each member it turns on refuses by the
  umbrella's name.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import woof.wrf_exact as exact
from woof.core import regional_speed as rs

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "regional-fast.md"

#: Switches the page names in a section heading that are not fast switches of the umbrella.
NOT_MEMBERS = {rs.ALL_FAST_ENV}


def _headed_switches(page: str) -> set[str]:
    # (Recast WOOF) the page and the code name three members in WOOF's spelling (WOOF_THOMPSON_F32, ...)
    return set(re.findall(r"^#{2,3} [^\n]*`((?:GPUWM|WOOF)_[A-Z0-9_]+)=1`", page, flags=re.M))


def _clear(monkeypatch, mode="fast"):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    for var in (*rs.ALL_FAST_MEMBERS, *rs.ALL_SUBSWITCH_ENVS, rs.ALL_FAST_ENV, rs.FAST_DEFAULTS_ENV,
                "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(var, raising=False)
    # Inside one of ArWen's own doors (regional_speed.arwen_door_scope), where the defaults apply.
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "1")
    monkeypatch.setenv("GPUWM_NUMERICS", mode)
    monkeypatch.setattr(exact, "ENABLED", False)


def test_the_page_documents_exactly_the_members():
    page = PAGE.read_text(encoding="utf-8")
    headed = _headed_switches(page) - NOT_MEMBERS
    assert headed == set(rs.ALL_FAST_MEMBERS), (sorted(headed - set(rs.ALL_FAST_MEMBERS)),
                                                sorted(set(rs.ALL_FAST_MEMBERS) - headed))
    for sub in rs.ALL_SUBSWITCH_ENVS:
        assert f"| `{sub}` |" in page, sub
    umbrella = page[page.index("## Every switch at once: `WOOF_FWD_SPEED_ALL=1`"):]
    umbrella = umbrella[:umbrella.index("\n## ", 1)]
    for member in rs.ALL_FAST_MEMBERS:
        assert f"`{member}" in umbrella, member


def test_there_is_one_door():
    assert not (REPO / "woof" / "experimental_fast.py").exists()
    for path in (PAGE, REPO / "woof" / "__init__.py"):
        assert "GPUWM_FAST_EXPERIMENTAL" not in path.read_text(encoding="utf-8"), path


def test_the_umbrella_reaches_every_member(monkeypatch):
    from woof.core import dycore_fast, nest_interp, rrtmg_fast, thompson_f32, thompson_fast_pow
    _clear(monkeypatch)
    monkeypatch.setenv(rs.ALL_FAST_ENV, "1")
    for member in rs.ALL_FAST_MEMBERS:
        assert member == rs.MASTER_ENV or rs.requested_by(member) == rs.ALL_FAST_ENV, member
    assert rs.fast_libm_enabled() and rs.les_fast_libm_enabled()
    assert thompson_f32.enabled() and thompson_fast_pow.enabled() and rrtmg_fast.enabled()
    assert dycore_fast.slow_enabled() and dycore_fast.deformation_enabled()
    assert nest_interp.fast_interp_enabled()


def test_zero_keeps_the_nest_interp_and_the_slow_forcing_off(monkeypatch):
    from woof.core import dycore_fast, nest_interp
    _clear(monkeypatch)
    monkeypatch.setenv(rs.ALL_FAST_ENV, "1")
    monkeypatch.setenv("GPUWM_NEST_FAST_INTERP", "0")
    monkeypatch.setenv("GPUWM_DYCORE_FAST_SLOW", "off")
    assert not nest_interp.fast_interp_enabled()
    assert not dycore_fast.slow_enabled()
    assert dycore_fast.acoustic_enabled()


def test_unset_turns_on_the_fast_defaults_only(monkeypatch):
    from woof.core import dycore_fast, nest_interp
    _clear(monkeypatch)
    assert not nest_interp.fast_interp_enabled()
    assert not dycore_fast.slow_enabled()
    for m in rs.ALL_FAST_MEMBERS:
        assert rs.requested_by(m) == (rs.BY_DEFAULT if m in rs.FAST_DEFAULT_ENVS else None), m
    assert set(rs.FAST_DEFAULT_ENVS) <= set(rs.ALL_FAST_MEMBERS)
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "0")
    assert all(rs.requested_by(m) is None for m in rs.ALL_FAST_MEMBERS)
    for mode in ("strict",):
        _clear(monkeypatch, mode=mode)
        assert all(rs.requested_by(m) is None for m in rs.ALL_FAST_MEMBERS)


def test_strict_refuses_the_nest_interp_by_the_umbrella_name(monkeypatch):
    from woof.core import nest_interp
    _clear(monkeypatch, mode="strict")
    monkeypatch.setenv(rs.ALL_FAST_ENV, "1")
    with pytest.raises(ValueError, match="WOOF_FWD_SPEED_ALL=1 is refused under strict"):
        nest_interp.fast_interp_enabled()


def test_a_word_that_is_not_on_or_off_is_refused(monkeypatch):
    from woof.core import nest_interp
    _clear(monkeypatch)
    monkeypatch.setenv("GPUWM_NEST_FAST_INTERP", "fast")
    with pytest.raises(ValueError, match="use 1"):
        nest_interp.fast_interp_enabled()

"""A plan review reads each of its tables once, not once per question (CPU tier).

`woof run-plan --physics-profiles` parsed the physics registry 5,253 times (32 of its 53 s on a loaded node), and a
plan review parsed the physics request-default table about 15,000 times (15 of 34 s).  The fit page waits for both,
and the four-card machine stopped the first at the page's 180 s limit (502) for an HRRR draft that was too big.
"""

from __future__ import annotations

import json
import tomllib

from woof import physics_menu, physics_source_defaults as psd


def test_the_request_default_table_is_parsed_once_per_version(tmp_path, monkeypatch):
    table = tmp_path / "request-defaults.v1.toml"
    table.write_bytes(psd.REQUEST_DEFAULTS.read_bytes())
    monkeypatch.setattr(psd, "REQUEST_DEFAULTS", table)
    parses = []
    real = tomllib.loads
    monkeypatch.setattr(psd.tomllib, "loads", lambda text, **kw: parses.append(1) or real(text, **kw))
    psd._request_document.cache_clear()
    profiles = physics_menu.shipped_profiles()
    first = [psd.suite_physics_defaults(profile) for profile in profiles for _ in range(5)]
    assert len(parses) == 1
    # Each answer is the caller's own: changing one changes nothing the next caller reads.
    for answer in first:
        answer["edited_by_a_caller"] = True
    assert all("edited_by_a_caller" not in psd.suite_physics_defaults(p) for p in profiles)
    # An edited table is read again.
    table.write_text(table.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    psd.suite_physics_defaults(profiles[0])
    assert len(parses) == 2
    psd._request_document.cache_clear()


def test_the_suite_menu_reads_the_registry_without_copying_it(monkeypatch):
    profiles = physics_menu.shipped_profiles()
    physics_menu.maturity(profiles[0])          # the one shared parse, if it was not made yet
    parses = []
    real = json.loads
    monkeypatch.setattr(json, "loads", lambda *a, **kw: parses.append(1) or real(*a, **kw))
    answers = [physics_menu.maturity(profile) for profile in profiles for _ in range(3)]
    assert parses == []
    assert {answer["verification_status"] for answer in answers}

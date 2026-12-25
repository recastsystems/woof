"""The RRFS tables correct MPAS-A's own microphysics as the MPAS suites do.

THE BREAKAGE THIS PREVENTS.  Both tables run Kessler, Thompson and WSM6 from the v8.4.2 modules and declared none of the
corrections those modules carry, so the same scheme made water on one route and kept it on the other."""
import pytest

from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842, Backend, table_declarations
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist, specification

NEW, OLD = "mpasphys_rrfs_44c0849", "mpasphys_rrfs"
IDS = {"mp_kessler": {"KS1", "WB3"}, "mp_thompson": {"WB1", "WB3", "WB8", "WB9", "WB10", "WB11", "WB12", "WB14", "WB15"},
       "mp_thompson_aerosols": {"WB1", "WB3", "WB8", "WB9", "WB10", "WB11", "WB12", "WB14", "WB15"}, "mp_wsm6": {"WB3", "WB5", "WB13"}}


def _run(scheme, table=NEW, mode="correct", extra="", **kw):
    deck = f"&physics config_physics_suite='hrrrv5' config_microp_scheme='{scheme}' /" + extra
    return route_namelist(deck, physics_mode=mode, table_key=table, **kw)


def _shared(run):
    return {name for name in run.corrections if name in CORRECTIONS_V842
            and "microphysics" in CORRECTIONS_V842[name]["slots"]}


@pytest.mark.parametrize("scheme", sorted(IDS))
def test_the_newer_table_applies_what_the_module_carries(scheme):
    run = _run(scheme)
    assert run.selectors["microphysics"] == scheme and _shared(run) == IDS[scheme]
    declared = specification(run)["slots"]["microphysics"]["cuda_entries"][scheme]["corrections"]
    assert set(declared) == IDS[scheme] == set(table_declarations("microphysics", scheme, Backend.HEX_CUDA))
    assert not _run(scheme, mode="exact").corrections
    one = min(IDS[scheme])
    assert _shared(_run(scheme, correct_skip=[one])) == IDS[scheme] - {one}


@pytest.mark.parametrize("scheme", ("mp_thompson", "mp_wsm6"))
def test_the_older_table_runs_the_same_schemes_and_applies_the_same(scheme):
    run = _run(scheme, OLD)
    entry = specification(run)["slots"]["microphysics"]["cuda_entries"][scheme]
    assert entry["module"].startswith("rrfs.") and set(entry["corrections"]) == IDS[scheme] == _shared(run)
    assert not _run(scheme, OLD, mode="exact").corrections


@pytest.mark.parametrize("named", (("WB13", "WB3", "WB5"), ()))
def test_the_older_wsm6_entry_hands_the_corrections_to_the_step(monkeypatch, named):
    from types import SimpleNamespace
    from woof.hex import rkind_libm
    from woof.hex.mpasphys import wsm6_v842
    from woof.hex.mpasphys.rrfs import wsm6
    seen = {}
    monkeypatch.setattr(rkind_libm, "wsm6_device_math_header", lambda: "")
    monkeypatch.setattr(wsm6_v842, "samples_1km", lambda call: False)
    monkeypatch.setattr(wsm6_v842, "step", lambda *a, **kw: seen.update(kw))
    wsm6.cuda_entry(SimpleNamespace(pools={"fields": {}, "constants": None, "options": {"l_diags": False}},
                                    corrections=named, options={}))
    assert tuple(seen.get("corrections", ())) == named


def test_tempo_takes_none_of_them():
    assert not _shared(_run("mp_tempo"))

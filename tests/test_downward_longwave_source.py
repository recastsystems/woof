"""Downward longwave has a source, or the run refuses to start.

THE DEFECT THIS FILE CLOSES.

``woof.core.physics.initialize_physics`` defaulted ``glw=300.0`` through
1.8.7, and ``woof/core/dudhia.py`` -- shortwave only -- returns
``glw=fields["glw"]``, the array it was handed, unchanged, on every
radiation call.  No production call site ever passed ``glw=``.  So every
run with ``ra_lw_physics = 0`` integrated a downward longwave of exactly
300.0 W m-2, everywhere, forever: a number with no relationship to
temperature, humidity or cloud, and one that looks entirely plausible in
a wrfout GLW row.

Radiative equilibrium at 300 W m-2 is 269.7 K.  A Gulf-coast October
night runs near 410 W m-2, or 291.6 K.  That ~105 W m-2 deficit is what
produced the shipped user report of 2 m dewpoints collapsing tens of
degrees below the airmass overnight.

WHAT WRF v4.6.1 DOES, read out of the source rather than remembered
(``phys/module_radiation_driver.F`` in the pinned reference bundle):

* ``radiation_driver`` returns at ``:1068`` only when BOTH streams are
  off, so ``ra_lw_physics = 0`` with ``ra_sw_physics > 0`` reaches
  ``lwrad_select`` at ``:1839``.  That select has cases for RRTM,
  Goddard, GFDL, CAM, RRTMG, RRTMG-fast, RRTMK, Held-Suarez and
  Fu-Liou-Gu -- and NO ``CASE (0)``.  It falls to ``CASE DEFAULT`` at
  ``:2245`` and calls ``wrf_error_fatal('The longwave option does not
  exist: lw_physics = 0')``.  Longwave-only is fatal too:
  ``swrad_select``'s ``CASE (0)`` at ``:2827`` calls ``wrf_error_fatal``
  for every ``lw_physics`` except Held-Suarez (``:2831-2835``), the one
  idealised case it excepts.
* With both streams off the driver returns early and ``GLW`` keeps its
  Registry-allocated 0.0 W m-2, which the land surface then consumes.

So woof refusing the shortwave-only pairing is WRF-conformant, and
woof's declared constant is a documented divergence from WRF's 0.0 in
the both-off case -- because zero downward longwave is not a physical
atmosphere either.

Every test here runs the real ``initialize_physics`` on a real card.
"""
# Replaced in 2.9.1 (the WRF exact chain): test_a_longwave_scheme_owns_the_buffer_and_gets_the_historical_fill -> test_a_longwave_scheme_owns_the_buffer_and_preserves_its_mode_fill.
from __future__ import annotations

import numpy as np
import pytest

from woof.core.physics import DECLARED_CONSTANT_GLW_WM2, _resolve_initial_glw

from conftest import requires_gpu  # noqa: E402


# ---------------------------------------------------------------------------
# The resolver, in isolation.  No card needed: it decides on selectors.
# ---------------------------------------------------------------------------

def test_the_constant_is_the_value_1_8_7_allocated():
    """Unchanged on purpose, so declaring it moves no existing column."""
    assert DECLARED_CONSTANT_GLW_WM2 == 300.0


@pytest.mark.parametrize("exact", [False, True])
def test_a_longwave_scheme_owns_the_buffer_and_preserves_its_mode_fill(monkeypatch, exact):
    """The breakage this prevents: the t=0 history frame is written before
    the first radiation call, so the unwritten buffer's fill IS what wrfout
    publishes at t=0.  With the old 300 fill every LW-active run published
    "GLW = 300 W m-2" in every column at t=0 (WRF publishes 0.0), and the
    matched woof-default-suite run and all 279 integrated combo-sweep runs
    differed from WRF in that word.  The fill is WRF's Registry 0.0; the
    carrier contract keeps any surface call from integrating it."""
    from woof.core import physics
    from woof.core.physics import SCHEME_GLW_UNWRITTEN_FILL_WM2
    monkeypatch.setattr(physics, "WRF_EXACT", exact)
    for lsm in (0, 2, 3, 4):
        value, provenance = _resolve_initial_glw(
            None, ra_lw_physics=4, radiation_active=True,
            sf_surface_physics=lsm)
        assert provenance == "scheme"
        expected = SCHEME_GLW_UNWRITTEN_FILL_WM2 if exact else DECLARED_CONSTANT_GLW_WM2
        assert value == expected
        assert value == (0.0 if exact else 300.0)


@pytest.mark.parametrize("exact", [False, True])
def test_selector31_initial_surface_flux_matches_its_native_zero(monkeypatch, exact):
    import woof.core.physics as physics
    monkeypatch.setattr(physics, "WRF_EXACT", exact)
    value, provenance = _resolve_initial_glw(
        None, ra_lw_physics=31, radiation_active=True, sf_surface_physics=2)
    assert np.float32(value).tobytes() == np.float32(0).tobytes()
    assert provenance == "scheme"


def test_a_typed_value_is_a_declaration_and_is_used_verbatim():
    """The idealised route: the caller says the number out loud."""
    value, provenance = _resolve_initial_glw(
        275.0, ra_lw_physics=0, radiation_active=True, sf_surface_physics=2)
    assert value == 275.0
    assert provenance == "declared"

    field = np.full((3, 4), 402.5, np.float32)
    value, provenance = _resolve_initial_glw(
        field, ra_lw_physics=0, radiation_active=False,
        sf_surface_physics=2)
    assert value is field
    assert provenance == "declared"


def test_a_buffer_nothing_reads_and_nothing_publishes_is_not_a_refusal():
    """No land surface and no radiation: GLW reaches no consumer or file."""
    value, provenance = _resolve_initial_glw(
        None, ra_lw_physics=0, radiation_active=False,
        sf_surface_physics=0)
    assert value == DECLARED_CONSTANT_GLW_WM2
    assert provenance == "unused"


@pytest.mark.parametrize("scheme,name", [(2, "Noah LSM"), (3, "RUC LSM"),
                                         (4, "Noah-MP")])
def test_a_land_surface_with_no_longwave_scheme_refuses(scheme, name):
    """The consumer case: something reads GLW and nothing computes it."""
    with pytest.raises(ValueError) as caught:
        _resolve_initial_glw(None, ra_lw_physics=0, radiation_active=True,
                             sf_surface_physics=scheme)
    message = str(caught.value)
    assert "ra_lw_physics=0" in message              # the offending key
    assert f"sf_surface_physics={scheme}" in message  # who reads it
    assert name in message
    assert "will not invent one" in message          # no silent substitution
    assert "ra_lw_physics=4" in message              # remedy 1
    assert "glw=<W m-2>" in message                  # remedy 2
    assert "glw=<array>" in message                  # remedy 3
    assert "269.7 K" in message and "410 W m-2" in message   # the physics
    assert "module_radiation_driver.F:2245" in message       # WRF's answer


def test_a_published_glw_row_with_no_longwave_scheme_also_refuses():
    """The publisher case: shortwave on, so wrfout carries a GLW row.

    Even with no land-surface scheme to consume it, an active radiation
    slot writes GLW into every history frame.  A fabricated field in a
    wrfout file is indistinguishable from a measured one downstream, so
    it is refused rather than written.
    """
    with pytest.raises(ValueError) as caught:
        _resolve_initial_glw(None, ra_lw_physics=0, radiation_active=True,
                             sf_surface_physics=0)
    assert "written to every wrfout frame" in str(caught.value)


# ---------------------------------------------------------------------------
# The real driver, on the card.
# ---------------------------------------------------------------------------

def _state(**overrides):
    from test_physics_driver import _base_config
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced

    cfg = _base_config(**overrides)
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 298.0 + 0.004 * np.asarray(z),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(
        cfg, coord, base,
        lambda z: 0.010 * np.exp(-np.asarray(z, np.float64) / 2400.0))
    return state, cfg


@pytest.mark.gpu
@requires_gpu
def test_initialize_physics_refuses_an_undeclared_constant_on_the_card():
    """End to end through the real entry point, not the helper."""
    from woof.core.physics import initialize_physics

    state, cfg = _state(ra_physics=0, ra_lw_physics=0, ra_sw_physics=1,
                        sf_surface_physics=2, sf_sfclay_physics=91,
                        bl_pbl_physics=1)
    with pytest.raises(ValueError, match="downward longwave"):
        initialize_physics(
            state, cfg, radiation_start_time=__import__(
                "datetime").datetime(2011, 4, 26, 8),
            radiation_latitude=np.full((cfg.ny, cfg.nx), 33.8),
            radiation_longitude=np.full((cfg.ny, cfg.nx), -87.29))


@pytest.mark.gpu
@requires_gpu
def test_a_declared_constant_still_runs_and_says_so_on_the_driver():
    """An idealised column that types the number keeps working."""
    import cupy as cp

    from woof.core.physics import initialize_physics

    state, cfg = _state(ra_physics=0, ra_lw_physics=0, ra_sw_physics=1,
                        sf_surface_physics=2, sf_sfclay_physics=91,
                        bl_pbl_physics=1)
    driver = initialize_physics(
        state, cfg, glw=DECLARED_CONSTANT_GLW_WM2,
        radiation_start_time=__import__("datetime").datetime(2011, 4, 26, 8),
        radiation_latitude=np.full((cfg.ny, cfg.nx), 33.8),
        radiation_longitude=np.full((cfg.ny, cfg.nx), -87.29))
    assert driver.glw_provenance == "declared"
    assert float(cp.asnumpy(driver.fields["glw"]).max()) == 300.0


# ---------------------------------------------------------------------------
# Door/engine parity: the load guard refuses EXACTLY what the resolver
# refuses, so a config either fails at load or runs.
# ---------------------------------------------------------------------------

def test_the_load_guard_and_the_resolver_refuse_the_same_selector_set():
    """Finding of record: a config must never pass the door and die deep.

    Sweeps every (lw, sw, sf_surface_physics) combination and asserts
    the config-load guard (physics_compat.constant_longwave_refusal,
    no token) refuses precisely when ``_resolve_initial_glw`` (no typed
    ``glw``) raises.  Both read
    ``physics_compat.downward_longwave_disposition``; this test is what
    keeps that true when someone edits one of them.
    """
    from types import SimpleNamespace

    from woof.physics_compat import constant_longwave_refusal

    for lw in (0, 4):
        for sw in (0, 1, 4):
            for surface in (0, 2, 3, 4):
                run = SimpleNamespace(
                    grid_id=1, ra_lw_physics=lw, ra_sw_physics=sw,
                    ra_physics=0, sf_surface_physics=surface)
                door = constant_longwave_refusal([run]) is not None
                try:
                    _resolve_initial_glw(
                        None, ra_lw_physics=lw, radiation_active=bool(lw or sw),
                        sf_surface_physics=surface)
                except ValueError:
                    engine = True
                else:
                    engine = False
                assert door == engine, (
                    f"lw={lw} sw={sw} sfc={surface}: load guard "
                    f"{'refuses' if door else 'admits'} but the engine "
                    f"{'refuses' if engine else 'admits'}")


def test_the_load_guard_names_the_consumer_the_classifier_returned(
        monkeypatch):
    """The door must not re-derive what the classifier already told it.

    ``downward_longwave_disposition`` returns ``(kind, consumer)``, and
    the engine and the receipt both use the returned name.  The door used
    to throw it away and subscript ``_GLW_CONSUMING_SURFACE_SCHEMES``
    again, which is a second, independent definition of "consuming": the
    first surface scheme the classifier calls consuming before that table
    lists it turns this refusal into ``KeyError``, and a guard that
    crashes is a guard that does not refuse.

    Stubbing the classifier is the whole point -- it is what lets the
    table and the classifier disagree today, on purpose, instead of
    waiting for a future scheme to do it by accident.
    """
    from types import SimpleNamespace

    from woof import physics_compat
    from woof.physics_compat import CONSTANT_DOWNWARD_LONGWAVE_ACK

    def run(surface):
        return SimpleNamespace(grid_id=1, ra_lw_physics=0, ra_sw_physics=1,
                               ra_physics=0, sf_surface_physics=surface)

    # Byte-for-byte, the reachable schemes are untouched by all of this.
    assert physics_compat.constant_longwave_refusal([run(2)]).startswith(
        "domain(s) 1 run Noah LSM (sf_surface_physics 2) with "
        "ra_lw_physics 0 -- no longwave scheme, with shortwave still ON "
        "(ra_sw_physics 1) -- so their downward longwave would be a fixed "
        "300 W m-2 for the whole forecast rather than a computed flux.")

    # A scheme the classifier consumes and the table has never heard of.
    for consumer, expected in (("Bogus LSM", "Bogus LSM"),
                               (None, "a GLW-consuming land-surface scheme")):
        monkeypatch.setattr(
            physics_compat, "downward_longwave_disposition",
            lambda **kw: (("consumed", consumer)
                          if int(kw["sf_surface_physics"]) == 5
                          else ("scheme", None)))
        assert 5 not in physics_compat._GLW_CONSUMING_SURFACE_SCHEMES
        refusal = physics_compat.constant_longwave_refusal([run(5)])
        assert refusal is not None, "consumed must refuse, not admit"
        assert expected in refusal
        assert "sf_surface_physics 5" in refusal
        assert CONSTANT_DOWNWARD_LONGWAVE_ACK in refusal   # the remedy


def test_the_receipt_line_tells_the_truth_for_every_disposition():
    """One source of truth: the receipt says what the engine enacts.

    The lw=0/sw=1/sfc=0 pairing used to get 'nothing reads or publishes
    GLW in this suite' with no token (false: the row is published) and
    'the land surface integrates this one number' with the token (false:
    there is no land surface).  Every (kind, declared) cell is asserted.
    """
    from types import SimpleNamespace

    from woof.physics_compat import CONSTANT_DOWNWARD_LONGWAVE_ACK
    from woof.runtime import downward_longwave_source

    def line(lw, sw, surface, *, token):
        exp = SimpleNamespace(acknowledgements=(
            (CONSTANT_DOWNWARD_LONGWAVE_ACK,) if token else ()))
        cfg = SimpleNamespace(ra_lw_physics=lw, ra_sw_physics=sw,
                              ra_physics=0, sf_surface_physics=surface)
        return downward_longwave_source(exp, cfg)

    assert "computed every radiation call" in line(4, 4, 2, token=False)
    consumed = line(0, 1, 2, token=True)
    assert "DECLARED CONSTANT 300" in consumed
    assert "Noah LSM" in consumed and "integrates" in consumed
    published = line(0, 1, 0, token=True)
    assert "DECLARED CONSTANT 300" in published
    assert "wrfout frame" in published
    assert "integrates" not in published        # nothing does
    unused_declared = line(0, 0, 0, token=True)
    assert "UNUSED" in unused_declared
    assert "no scheme and no" in unused_declared
    unused = line(0, 0, 0, token=False)
    assert "nothing reads or publishes GLW" in unused
    # Guarded configurations without the token cannot arrive through
    # build_experiment; a hand-assembled experiment gets the accurate
    # refusal sentence, never the unused one.
    for lw, sw, surface in ((0, 1, 2), (0, 1, 0), (0, 0, 2)):
        no_source = line(lw, sw, surface, token=False)
        assert "NO SOURCE" in no_source, (lw, sw, surface, no_source)


def test_the_tree_report_names_every_domain_not_just_the_root():
    """The tree receipt's stated job is to name where EACH domain's
    longwave comes from; it used to print one line describing the root.
    Asserted on a real two-domain experiment built from the shipped MYNN
    no-radiation descriptor, geometry shrunk.
    """
    import tomllib
    from pathlib import Path
    from types import SimpleNamespace

    from woof.experiment import build_experiment
    from woof.runtime import resolved_tree_config_report

    raw = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "configs"
         / "real74_4dom_mynn_norad.toml").read_text(encoding="utf-8"))
    raw.pop("case_data", None)
    raw["domain"] = raw["domain"][:2]
    raw["domain"][0]["nx"] = 60
    raw["domain"][0]["ny"] = 50
    raw["domain"][1].update({"nx": 48, "ny": 40,
                             "i_parent_start": 12, "j_parent_start": 12})
    exp = build_experiment(raw, source="<tree-report-probe>")
    report = resolved_tree_config_report(
        exp, SimpleNamespace(resolved_inputs=lambda: []),
        SimpleNamespace(fingerprint="0" * 8))
    for grid_id in (1, 2):
        line = [l for l in report.splitlines() if l.startswith(
            f"  domain.d{grid_id:02d}.radiation.downward_longwave = ")]
        assert len(line) == 1, (grid_id, report)
        assert "DECLARED CONSTANT 300" in line[0]
    # The root-only spelling is gone; a reader can no longer mistake one
    # root line for a statement about the children.
    assert "\n  radiation.downward_longwave" not in report


def test_the_hrrr_state_proof_tool_declares_its_frozen_constant():
    """Finding of record: the TEST was patched while the TOOL kept the
    refused call.  The tool's frozen namelist is lw=0/sw=1/Noah -- the
    consumed disposition -- so its ``initialize_physics`` call must type
    ``glw=``.  Checked in the tool's AST, so reverting the tool edit
    while its green test still passes goes red HERE.
    """
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1]
              / "tools" / "hrrr_state_proof.py").read_text(encoding="utf-8")
    calls = [node for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Call)
             and getattr(node.func, "id", getattr(node.func, "attr", None))
             == "initialize_physics"]
    assert calls, "tools/hrrr_state_proof.py no longer calls initialize_physics"
    for call in calls:
        keywords = {kw.arg for kw in call.keywords}
        assert "glw" in keywords, (
            f"initialize_physics call at line {call.lineno} of "
            "tools/hrrr_state_proof.py passes no glw=; its frozen d01 "
            "namelist runs Noah with ra_lw_physics 0, so the call refuses "
            "at runtime without the declaration")


# ---------------------------------------------------------------------------
# The preflight and instrument paths, on the card.
# ---------------------------------------------------------------------------

def _small_declared_experiment():
    """configs/real74_4dom_mynn_norad.toml shrunk to one 24x20 domain.

    The real file is the point: it is one of the two configs that exist
    ONLY to measure device footprint with ``woof check --alloc``, and
    the one the false refusal was reproduced on.  Only the geometry is
    shrunk so the alloc proof fits beside a test suite.
    """
    import tomllib
    from pathlib import Path

    from woof.experiment import build_experiment

    raw = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "configs"
         / "real74_4dom_mynn_norad.toml").read_text(encoding="utf-8"))
    raw.pop("case_data", None)
    raw["domain"] = raw["domain"][:1]
    raw["domain"][0]["nx"] = 24
    raw["domain"][0]["ny"] = 20
    return build_experiment(raw, source="<alloc-declared>")


def test_a_declared_experiment_can_name_its_own_constant():
    """The acknowledgement names the CLAIM; the field names the NUMBER.

    Until ``[experiment] constant_glw_wm2`` existed, an experiment whose
    case radiates near 410 W m-2 had to run at the shipped 300 and call
    the difference declared -- the engine accepts any float, and only the
    config had no way to say one.  The field is readable exactly where
    the fabrication is declared, because a number that looks like it took
    effect and did not is the defect this whole guard is about.
    """

    import tomllib
    from pathlib import Path

    import pytest as _pytest

    from woof import runtime
    from woof.core.physics import DECLARED_CONSTANT_GLW_WM2
    from woof.experiment import build_experiment
    from woof.physics_compat import CONSTANT_DOWNWARD_LONGWAVE_ACK

    raw = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "configs"
         / "real74_4dom_mynn_norad.toml").read_text(encoding="utf-8"))
    raw.pop("case_data", None)
    raw["domain"] = raw["domain"][:1]
    raw["domain"][0]["nx"] = 24
    raw["domain"][0]["ny"] = 20

    exp = build_experiment(dict(raw), source="<declared-default>")
    assert CONSTANT_DOWNWARD_LONGWAVE_ACK in exp.acknowledgements
    assert runtime.declared_constant_glw(exp) == DECLARED_CONSTANT_GLW_WM2

    named = dict(raw)
    named["experiment"] = dict(raw["experiment"]) | {"constant_glw_wm2": 410.0}
    exp = build_experiment(named, source="<declared-410>")
    assert runtime.declared_constant_glw(exp) == 410.0

    undeclared = dict(raw)
    undeclared["experiment"] = dict(raw["experiment"]) | {
        "constant_glw_wm2": 410.0,
        "acknowledgements": [
            token for token in raw["experiment"].get("acknowledgements", [])
            if token != CONSTANT_DOWNWARD_LONGWAVE_ACK],
    }
    with _pytest.raises(ValueError) as caught:
        build_experiment(undeclared, source="<undeclared-410>")
    assert "constant_glw_wm2" in str(caught.value)
    assert CONSTANT_DOWNWARD_LONGWAVE_ACK in str(caught.value)

    negative = dict(raw)
    negative["experiment"] = dict(raw["experiment"]) | {
        "constant_glw_wm2": -1.0}
    with _pytest.raises(ValueError, match="finite positive"):
        build_experiment(negative, source="<negative>")


def test_an_absent_constant_leaves_the_restart_identity_where_it_was():
    """ABSENT stays absent, the convention every added field follows.

    A new experiment field that serialized as ``null`` would move the
    fingerprint of every experiment written before it existed and refuse
    every checkpoint on disk, so the identity payload drops it when it is
    None and binds it when it is declared -- a resume across 300 and 410
    is not the same trajectory.
    """

    from woof.core.model import restart_identity_payload

    exp = _small_declared_experiment()
    assert "constant_glw_wm2" not in restart_identity_payload(exp)
    from dataclasses import replace
    assert restart_identity_payload(
        replace(exp, constant_glw_wm2=410.0))["constant_glw_wm2"] == 410.0


@pytest.mark.gpu
@requires_gpu
def test_alloc_preflight_reaches_the_device_for_a_declared_config():
    """Finding of record: ``woof check --alloc`` false-refused every
    config that correctly declared the constant, because preflight's
    driver materialization never typed the declaration the preparers
    type.  The experiment here carries the token (asserted), and the
    alloc proof must therefore construct the full driver set and report.
    """
    from woof.core.preflight import run_alloc_preflight
    from woof.physics_compat import CONSTANT_DOWNWARD_LONGWAVE_ACK

    exp = _small_declared_experiment()
    assert CONSTANT_DOWNWARD_LONGWAVE_ACK in exp.acknowledgements
    report = run_alloc_preflight(exp)
    assert report.free_before_bytes > 0
    assert report.pool_used_peak_bytes > 0


@pytest.mark.gpu
@requires_gpu
def test_the_health_census_instrument_survives_the_lw0_combinations():
    """Finding of record (at risk): the census sweeps sf_surface_physics
    with radiation inherited from its base descriptor, so aimed at a
    no-radiation descriptor its ``initialize_physics`` call refused.
    ``_attach_driver`` is the census's real call path; run it on the
    exact exposed combination (lw=0, Noah) and on the scheme path.
    """
    from datetime import datetime

    from tools.health_field_census import _attach_driver

    state, cfg = _state(ra_physics=0, ra_lw_physics=0, ra_sw_physics=1,
                        sf_surface_physics=2, sf_sfclay_physics=91,
                        bl_pbl_physics=1)
    driver = _attach_driver(state, cfg, datetime(2011, 4, 26, 8),
                            33.8, -87.29)
    assert driver.glw_provenance == "declared"


#: evidence/glw-source/glw_noop_probe.py and full-radiation.lane-glw.digests.txt, byte for byte.  They stood outside tests/,
#: and the public tree does not carry evidence/: the test below failed there on a missing file.
_NOOP_PROBE = r'''"""Byte-identity probe: a full-radiation run must be untouched by the GLW lane.

Run the SAME integration under two trees and compare the printed digests.
Anything but an exact match on every line means the lane moved a healthy,
correctly-configured run, which is a certification event.

    python glw_noop_probe.py <tree-root>

The tree's ``tests`` directory is put at the FRONT of sys.path and the
tree root right after it, so the config helper and the ``conftest`` it
imports come from the tree under test rather than from whichever copy
happens to be installed.  The order matters: the root carries a
``conftest.py`` of its own (the line-ending arming hook), and with the
root first ``import conftest`` resolved that one and ``requires_gpu``
was not there (proof/node-reds-276).  ``woof.__file__`` is printed
first; if it is not inside the named tree the measurement is void.
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "tests"))

import numpy as np  # noqa: E402

import woof  # noqa: E402

print(f"tree            = {root}")
print(f"woof.__file__  = {Path(woof.__file__).resolve()}")
assert Path(woof.__file__).resolve().is_relative_to(root), "VOID: wrong tree"

import cupy as cp  # noqa: E402

from woof.core.diagnostics import update_diagnostics  # noqa: E402
from woof.core.grid import make_base_state, make_vertical_coord  # noqa: E402
from woof.core.moist import init_moist_balanced  # noqa: E402
from woof.core.physics import initialize_physics  # noqa: E402
from test_physics_driver import _base_config  # noqa: E402


#: A full-radiation suite: BOTH streams on, so a longwave scheme owns GLW
#: and writes it every radiation call.  This is precisely the "healthy,
#: correctly-configured run" the lane may not move.
SUITE = dict(nx=4, ny=3, nz=24, dt=60.0, time_step_sound=4,
             mp_physics=6, ra_physics=0, ra_lw_physics=4, ra_sw_physics=4,
             radt_minutes=12.0, bldt=0.0,
             sf_sfclay_physics=91, sf_surface_physics=2, bl_pbl_physics=1)

START = datetime(2011, 4, 26, 8)
LAT, LON = 33.8, -87.29
STEPS = 6


def digest(array) -> str:
    host = cp.asnumpy(array) if hasattr(array, "__cuda_array_interface__") \
        else np.asarray(array)
    return hashlib.sha256(np.ascontiguousarray(host).tobytes()).hexdigest()


cfg = _base_config(**SUITE)
coord = make_vertical_coord(cfg.nz)
base = make_base_state(coord, lambda z: 298.0 + 0.004 * np.asarray(z),
                       p_surf=cfg.p_surf, ztop=cfg.ztop)
state = init_moist_balanced(
    cfg, coord, base,
    lambda z: 0.010 * np.exp(-np.asarray(z, np.float64) / 2400.0))
state.u[...] = cp.float32(6.0)
state.v[...] = cp.float32(0.5)

landmask = np.ones((cfg.ny, cfg.nx), np.float64)
landmask[:, -1] = 0.0
tsk = np.full((cfg.ny, cfg.nx), 299.0)
tsk[:, landmask[0] == 0.0] = 296.0
soil_t = np.stack([tsk - 0.5, tsk - 1.0, tsk - 1.5, tsk - 2.0])
soil_m = np.full((4, cfg.ny, cfg.nx), 0.31)
soil_m[:, landmask == 0.0] = 1.0

driver = initialize_physics(
    state, cfg, landmask=landmask, tsk=tsk,
    soil_temperature=soil_t, soil_moisture=soil_m, liquid_moisture=soil_m,
    ivgtyp=np.where(landmask, 10, 17), isltyp=np.where(landmask, 6, 14),
    vegfra=55.0, tmn=286.0, pblh=700.0,
    radiation_start_time=START,
    radiation_latitude=np.full((cfg.ny, cfg.nx), LAT),
    radiation_longitude=np.full((cfg.ny, cfg.nx), LON))

print(f"glw_provenance  = {getattr(driver, 'glw_provenance', '<absent>')}")
print(f"ALLOC glw       = {digest(driver.fields['glw'])}")

for _ in range(STEPS):
    update_diagnostics(state)
    driver.compute(state, cfg)
    state.elapsed_seconds += cfg.dt

print(f"steps           = {STEPS}")
for name in sorted(driver.fields):
    print(f"FIELD {name:<28s} {digest(driver.fields[name])}")
for name in ("rthratenlw", "rthratensw"):
    value = getattr(driver, name, None)
    if value is not None:
        print(f"TEND  {name:<28s} {digest(value)}")
for name in ("theta", "qv", "u", "v", "w", "mup"):
    value = getattr(state, name, None)
    if value is not None:
        print(f"STATE {name:<28s} {digest(value)}")
'''

_NOOP_DIGESTS = r'''tree            = <tree>
woof.__file__  = <tree>/woof/__init__.py
glw_provenance  = scheme
ALLOC glw       = ee1a2ed803ea616511c0766ac303b3014f9b5a9d361b4488fa1b59c0827e6705
steps           = 6
FIELD acgrdflx                     27cdd62702a3740a8576ade7ad1677bdf70c68ff5f0f5dbcc8c5bdb8ba94f56c
FIELD achfx                        7dfd074d76cf6dc2249b25f74b27c6f01c042171c33769cc70f0fa2e7227fe28
FIELD aclhf                        6a1f67c74a4ddb6994d4908393815922fc5a6f21b9ad79b894df78ec7a24506f
FIELD aclwdnb                      b00fcefff55c6ecec50bd519e2a2717da4db2aaf66eb40622999bad6b9360afd
FIELD aclwdnbc                     b00fcefff55c6ecec50bd519e2a2717da4db2aaf66eb40622999bad6b9360afd
FIELD aclwdnt                      17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD aclwdntc                     17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD aclwupb                      e504fe9cb93e2309a63517bbb01bc04c6bc7ffefd3d91fde3857ac4663c89b0a
FIELD aclwupbc                     e504fe9cb93e2309a63517bbb01bc04c6bc7ffefd3d91fde3857ac4663c89b0a
FIELD aclwupt                      ef1b047e86a09842cb2287042f070150b431af1748eddc2b8cbf5043224fb816
FIELD aclwuptc                     ef1b047e86a09842cb2287042f070150b431af1748eddc2b8cbf5043224fb816
FIELD acsnom                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acsnow                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acswdnb                      17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acswdnbc                     17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acswdnt                      17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acswdntc                     17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acswupb                      17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acswupbc                     17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acswupt                      17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD acswuptc                     17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD albbck                       8d99902e90e7202dc3822be207dfca0f90e9ac66f7afe2f3940f4d1f10a08e8e
FIELD albedo                       8d99902e90e7202dc3822be207dfca0f90e9ac66f7afe2f3940f4d1f10a08e8e
FIELD br                           bfd8da3fa80214a92976c9666ed80a1d634ce34aaeb47807d9237e353d3cd382
FIELD canwat                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD cd                           ab41299fe7292d2fe9d7a050c898738e6cbc81d4c77a73f7911950aff8dfac60
FIELD cda                          f4bd9b4b10943493683fc77ce9bdd4e2f81e74417abeb40ef59553ff4d8c83a7
FIELD chklowq                      6ea78411bee8a810b9a18819c5a4ac7c827e71678cc4d1db9a0ab8c8d8a9b2e2
FIELD chs                          0635c2f500ad118dac164aa9acb9f90f20e0a5dc2aa2084f4372fd53e22fc728
FIELD chs2                         d5c584cfe206b0e710e0f5531ee49759697e2503c42b0065e69c6bbce1272d77
FIELD ck                           208c3d5c44373f7ed979b621704472f38e2cfae94e54834a9248e956d5313a7e
FIELD cka                          5a7121ce27edeeaa7a0d9fd69075ae4af129e72a364ec6a633d6c0275ec7165e
FIELD coszen                       768cda332761026b3aede9166eaa2a586c71c9202b427776bbfed90a398cc256
FIELD cpm                          412f7c7d3c8d95eb5ca3617d67a56b8f40f60a5e8ee345506dee7cccfb915177
FIELD cqs2                         d5c584cfe206b0e710e0f5531ee49759697e2503c42b0065e69c6bbce1272d77
FIELD dz8w1                        04348209e19b805340e53ca603f0549a6c8c31740a793af461b1abae56e96544
FIELD ebal                         17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD embck                        ce1c0c34125441939ec6328afa931a4a61f18f19ae80dd2c52462f3a0aa252a7
FIELD emiss                        0339d6dbfd670e5528f640e5ac9406a9d62699fd758dd19e0a2438bab575ac4e
FIELD exch_h                       ff352d303ecad916fdceb9591c93f29b4699825a132efba9eace121c8055c908
FIELD exch_m                       23ae6cc0e7f181794c5452ad0f30668ca1f6e538ba012cd2fe0252e527b97c17
FIELD fh                           14e92c6985786e849a711ea9f0b89b56ac51dfb45f564743ab420c2943e778af
FIELD flhc                         881b57d62f23572902619471dd139c61480876daf30e72e5a558d56c2825a47f
FIELD flqc                         b285cac5679b553183df80617ff5586b704bcb8dcad6a7df328b6f35f82c7dbc
FIELD fm                           ca30fe2b4c8735ab096fd8209d2e4fcbaaecc48d4753041c47838e5c3e096875
FIELD glw                          60e0175182615fe9ca9942018e1a6964a06854f989159843cb79dc625290e753
FIELD grdflx                       61f16e8ed06d3d840fe32dcd7a548866316a212018bba5b471c6d9ea790f81fc
FIELD gz1oz0                       ccba154fe6b43279d6ac54fe6b8043bbc8fb658ae6a899f106a53bfea8d7d142
FIELD hfx                          513b528097fa76e64d9a6fec56f33b2b6ab2739ce31b3738a196611adc1e4da4
FIELD isltyp                       79307b8c4939a3ad2bcc1687161623bf646d677f7c701cbd33ad0f0019d5b62e
FIELD ivgtyp                       d9f64bfd7af052d932ce50f35b29d5a8ec6c720495ed9d4e93a459d58ec14b1c
FIELD kpbl                         7aa5c1c5c3c2cfe80fee1813b7630f46246156459d79d56e9e9c2648fc1c7db9
FIELD lai                          e6a2c6508a49f74f9efec310dfe1d44a69ca1864a6b77dd37879e641b2f394aa
FIELD lakemask                     17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD landmask                     2f63dc05b2da824ce198349b5c28ce235a6ee813835e4b1b46764e1a9320b856
FIELD lh                           a0602127ccfad58bb1b7bb3cd1c1e12156908adcae5d732d081a0d4ef32c8e34
FIELD lwdnb                        60e0175182615fe9ca9942018e1a6964a06854f989159843cb79dc625290e753
FIELD lwdnbc                       60e0175182615fe9ca9942018e1a6964a06854f989159843cb79dc625290e753
FIELD lwdnt                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD lwdntc                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD lwupb                        569330a47b3f4a2a9e14dc3c3e976fffb89e1f21a0a653a7c3c331045e25b63c
FIELD lwupbc                       569330a47b3f4a2a9e14dc3c3e976fffb89e1f21a0a653a7c3c331045e25b63c
FIELD lwupt                        616ace5764ae5ce1812c366d1dbb0a629a9e527de50060866fe126319c40cbd1
FIELD lwuptc                       616ace5764ae5ce1812c366d1dbb0a629a9e527de50060866fe126319c40cbd1
FIELD mavail                       6ea78411bee8a810b9a18819c5a4ac7c827e71678cc4d1db9a0ab8c8d8a9b2e2
FIELD mol                          b2315885bde27082197b3d5f1d3b46621dcce7146c7b488b7de0d813afe78b77
FIELD noahres                      8e54b65f1d525a55f1a27d080f0b625d672a49e91d3575419a03f71f7b6ce112
FIELD p_hyd                        315cab88b38d0a9f50fb44bcde8d3b20957a0541899ecee1dd0928d9b1cd99ca
FIELD pblh                         bdfeb4e8e26d6f7f57dffeaf6fb9d5ca87cbc14043800a13ddb06ea8418ab2b7
FIELD potevp                       ad413cd1a0ba85f171265f73ba065684152fef65fa0d2625b78133c27223847c
FIELD psfc                         9cd408464814d4df7b14222c3309012e00babe07d723046cb51a8f12ee780c9c
FIELD psih                         666d8d59c9d168a4302ef21f54ed9c3b83dbab4b08d5d5f2ff075230c352c9f5
FIELD psim                         666d8d59c9d168a4302ef21f54ed9c3b83dbab4b08d5d5f2ff075230c352c9f5
FIELD q2                           f18f57449b31177e6c986c336acc41184f2c1c7480462c688864c1e645153286
FIELD qfx                          1e26541c33cbbad40b3b16c3b66cc710c78046816483d15f49324536d97f2c55
FIELD qgh                          98f54c0232c11d0a1e38c11f28f6c0fb7bea33b69d7b5d7bc990ce89e7216b10
FIELD qsfc                         9711aa62a8d3f7ee5284f13e0433a4adbd9bad7c9475289a80fef3e98a3be2ac
FIELD qv1                          3672caa83d4e9ca1b5e831d3555ce74ef5add3bcd13cf8d15ced0dc898cfaace
FIELD rainbl                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD refd_max                     17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD regime                       f5f2e4209ec912b0ccaa6b06bca1718d0e0a385126898e5a8a47f8c1133a7d9f
FIELD reslin                       785967549ece8b66346d3c6531889a72061867a01f4e9c2370f6967a5424cd07
FIELD rib                          bfd8da3fa80214a92976c9666ed80a1d634ce34aaeb47807d9237e353d3cd382
FIELD rmol                         2ff94aa92844dabd995651ecc26abb14053c5e4ce33cc7335d4d431e06d26613
FIELD sfcprs                       1004b75bad1dfe4854e0e9781c0e6d4d3233b4dc7360b719fa98d7921f4e1ff0
FIELD sfcrunoff                    17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD sfctmp                       fdf44e3c40154afa2527659a4fae982d2e9bb1a27e024dc3758102e88d3d88f3
FIELD sh2o                         419a1328fe02d98d5a1a71f3717f10c768fe6949d7b142c011307e36b53f7395
FIELD shdmax                       3ea7facca42f6f07d4e81f2c96833100b3934e62074f69db3a6d4f9140165a9e
FIELD shdmin                       6fc7e945e6303b15e4624d4d22193d7e6f42f6bec101cbeb12cdeba5efcf758d
FIELD smcrel                       404994c8057953ccd8502e59f3f6ca302fe1e3c99f66018035a928dcca2eef4b
FIELD smois                        419a1328fe02d98d5a1a71f3717f10c768fe6949d7b142c011307e36b53f7395
FIELD smstav                       66172456ea92d95778bf677ed152ad483107643b5ba485610d54f76e81dc7d14
FIELD smstot                       c170b22a37ffba2343fe04249bfcc7d0c25585d89d4d2a0449d1836ae4706e94
FIELD snoalb                       b89d075ccc3177f928ee97313863af87d776d1ec9836abe19633580a02b37ebd
FIELD snopcx                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD snotime                      17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD snow                         17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD snowc                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD snowh                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD sr                           17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD sst                          ca7859ab66ba42265d737ff18b3ecb4fc98c63f4132d3df4f719ef6a0d7c6d8b
FIELD sstsk                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swddif                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swddir                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swddni                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swdnb                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swdnbc                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swdnt                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swdntc                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swdown                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swnorm                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swupb                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swupbc                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swupt                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD swuptc                       17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD t2                           2043e798dd895dacaeb7e1e46d73218631d2df00539e2fa17eb2723f67d73f47
FIELD th2                          886b1662bd9a8ea538a6e5ac2373d7b1b15ff3daff37a352226dee3694b92f5e
FIELD tmn                          68f7188dcd6411ea38c5d3021fbce6a8453cec36a1319921f653cf467453b526
FIELD tsk                          0397dfbcbf918e633ce1fb69b728f64675c62a5a47aef3a604c78a4921477632
FIELD tslb                         96490b41c0980e7bdd2406e29c875f64dcce77c67c6aef2a18f918d995cdea90
FIELD u10                          90ee202c14968f6dc3a4e5b9b931b44b76753c1ab93c103001c746ca0bbebb27
FIELD udrunoff                     f8662e1512eb8ef887bad722b5d458881581583777fffedb696b5e3369c34e9b
FIELD ust                          10f38441e1444093eb91c73e49315a2c79726eff3186eb28e17576cb0fcc3bc8
FIELD ustm                         30a1f3c63bb67fe9400bb17a78e00ced02eaf54739c483eb981e81e9ec27d717
FIELD v10                          fd029e6ecfe0e4fde7935db02442340cfd43dae59c0209993cb685bb53dffe0e
FIELD vegfra                       fcc41ac0706c86b0784dd0348e805e178a8a4a604775b94f3eebc673c9f2fed9
FIELD wspd                         40e051798918de3ef279f36b7b3b902882b1dcbc194880947a38382c0ded7024
FIELD xice                         17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD xicem                        17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
FIELD xland                        f5f2e4209ec912b0ccaa6b06bca1718d0e0a385126898e5a8a47f8c1133a7d9f
FIELD z0                           9010d431d4b2464fe4273ad2d695d8f59595e5d9b73b9a7f1efa9bef1bff8311
FIELD znt                          a34a17ce77579daa8f4b52d6f4e641b13899dd6785dd879be6293bc3fe6e5149
FIELD zol                          b8f7368e0fa60e772908cc401f730a194b555841d1c86f71d631f96f51ec6502
TEND  rthratenlw                   68b92438e2e8f01b0d9badfe56fb90284f7a5afcb264d92404058b6ab7db319e
TEND  rthratensw                   4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33
STATE qv                           3bd814c1180e8993749946b48489974a999b912856305de5ba136ab09971deaa
STATE u                            c6f1902c4cfa3c8a5d1c7daf8ac077f847ab6177d67350adf15d6cb8312b93bd
STATE v                            8711c5b9d8351f657309eedaf24de83a92a9caf48ce942eda500595cb152572d
STATE w                            655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273
STATE mup                          17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1
'''


@pytest.mark.gpu
@requires_gpu
def test_the_committed_noop_digest_receipt_reproduces(tmp_path):
    """Finding of record: the full-state byte-identity proof was run by
    hand and gated by nothing.  This test runs the committed probe
    (_NOOP_PROBE above -- the artifact itself, as a
    subprocess) against THIS tree and compares every digest line with
    the committed receipt, so any future change that moves a healthy
    full-radiation run goes red here rather than at certification.
    After an intentional physics or output-inventory change, regenerate
    the receipt with that same probe: its stdout is the receipt (the two
    tree-path lines may carry any path; they are not compared).

    The byte comparison runs on every card.  It used to run only on a
    card named "RTX 5090" and skip everywhere else, on the belief that
    the digests were card-specific; measured at 3.0.16 (9e86d07438) they
    are not.  The probe's output after the two path lines was byte-
    identical on an RTX 5090 and an RTX 5070 Ti (sm_120) and an RTX 4090
    (sm_89), each run twice, under CUDA 13 (NVRTC 13.4.92) and, on the
    5070 Ti, under CUDA 12 (cupy-cuda12x, NVRTC 12.9.86) as well.  The
    name gate also hid the receipt going stale: 04e65faa5f added three
    all-zero carriers (swddif, swddir, swddni) and every non-5090 run
    stayed green over the missing lines.  A card or toolkit that really
    does give other bytes is a finding to read, not a reason to skip.
    """
    import subprocess
    import sys
    from pathlib import Path

    import cupy as cp

    root = Path(__file__).resolve().parents[1]
    probe = tmp_path / "glw_noop_probe.py"
    probe.write_text(_NOOP_PROBE, encoding="utf-8", newline="\n")
    result = subprocess.run(
        [sys.executable, str(probe), str(root)],
        capture_output=True, text=True, timeout=600)
    if result.returncode != 0 and "cudaErrorNoDevice" in result.stderr:
        # HARNESS CONDITION, not a probe verdict: THIS process holds the
        # device (requires_gpu passed and the cupy import above worked),
        # yet the child's very first enumeration saw none.  The child
        # inherits this environment unchanged and runs no woof code
        # before that first cp.zeros, so nothing the probe measures has
        # executed -- the environment withheld the device from child
        # processes.  Seen on a containerized rental mid-session (2.0
        # battery, node 7: parent shard green for 3127 GPU tests around
        # this row, probe + test bytes identical at the passing 1.9.1
        # base).  A digest mismatch, a probe crash past enumeration, or
        # any other nonzero exit still FAILS below.
        pytest.skip(
            "the probe subprocess could not see a CUDA device although "
            "this process holds one; the environment withheld device "
            "visibility from child processes, so the byte-identity "
            "measurement is void here rather than failed: "
            + result.stderr[-500:])
    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.splitlines()
    by_key = {key.strip(): value.strip() for key, _, value in
              (line.partition("=") for line in lines) if key.strip()}
    # Non-vacuity on any card: the scheme wrote GLW over the allocated
    # fill, and the provenance says a scheme owns it.
    assert by_key["glw_provenance"] == "scheme"
    post_glw = [line for line in lines if line.split()[:2] == ["FIELD", "glw"]]
    assert post_glw and post_glw[0].split()[-1] != by_key["ALLOC glw"]

    receipt = _NOOP_DIGESTS.splitlines()
    props = cp.cuda.runtime.getDeviceProperties(0)
    device = (f"{props['name'].decode()} "
              f"(sm_{props['major']}{props['minor']})")
    # Drop the two tree-path header lines from both sides; every
    # remaining line -- fill value, step count, every digest -- must
    # match byte for byte, on any card.
    assert lines[2:] == receipt[2:], (
        f"the GLW no-op probe on {device} does not reproduce "
        f"_NOOP_DIGESTS")


@pytest.mark.gpu
@requires_gpu
def test_a_full_radiation_run_is_untouched_by_any_of_this():
    """THE no-op proof, on the configuration this lane must not move.

    Both streams on: the GLW buffer is scratch that the longwave scheme
    overwrites at its first radiation call, and its allocated contents
    are WRF's own unwritten word, 0.0 (they were 300, which the t=0
    history frame then published as a downward longwave nobody computed;
    see _resolve_initial_glw).  Compared as raw bytes, not as floats, so
    a negative zero cannot pass.
    """
    import cupy as cp

    from woof.core.physics import initialize_physics

    state, cfg = _state(ra_physics=0, ra_lw_physics=4, ra_sw_physics=4,
                        sf_surface_physics=2, sf_sfclay_physics=91,
                        bl_pbl_physics=1)
    driver = initialize_physics(
        state, cfg,
        radiation_start_time=__import__("datetime").datetime(2011, 4, 26, 8),
        radiation_latitude=np.full((cfg.ny, cfg.nx), 33.8),
        radiation_longitude=np.full((cfg.ny, cfg.nx), -87.29))
    assert driver.glw_provenance == "scheme"
    allocated = cp.asnumpy(driver.fields["glw"])
    from woof.wrf_exact import ENABLED
    expected = np.full(allocated.shape, 0.0 if ENABLED else 300.0, allocated.dtype)
    assert allocated.tobytes() == expected.tobytes()

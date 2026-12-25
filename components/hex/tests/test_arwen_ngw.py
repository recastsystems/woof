"""The opt-in non-orographic gravity-wave drag on the WOOF-ArWen route (woof.hex.arwen_ngw): switch, typing, wiring and
the tendency against the scheme's own reference columns.

CPU tier: the switch (``config_ngw_scheme``, ``--ngw``) resolves, types and refuses as documented, and off resolves
exactly as a run that never names it; the two hooks sit where the drag must run in the WOOF-ArWen phase one; the door,
builder and MPAS-route refusals fire; admission charges the drag's local-memory store.  Card tier (the ``gpu``
marker, tools/battery/gpu_gates.txt, scheduled through the card queue): the adapter's u, v and theta rates on the
UGWP replay deck's synthetic columns (tests/ugwp_ngw_native/compare_standalone.py's construction, at 55 levels and
at the 127-level 45 km-top shape) word for word against the native Fortran oracle when ``MPAS_UGWP_ORACLE_WORK``
names its build (``native/liboracle.so``), else against the port called directly.
"""
from __future__ import annotations

import argparse
import ctypes as C
from datetime import datetime, timezone
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import arwen_ngw
from woof.hex.errors import ConfigurationRefusal


# ---------------------------------------------------------------- CPU tier: the switch

def _resolve(overrides, suite="tempo_edmf"):
    from woof.hex.physics_suites import resolve_physics
    return resolve_physics(suite, overrides, mesh="global-120km")


# Resolving this suite plans its scalar block from the engine's column seam, whose module imports CuPy: on a
# machine without CuPy the selection is refused by name (woof.hex.physics_suites), so these run where CuPy is
# installed (tier 3; no device is needed).
@pytest.mark.gpu
def test_off_resolves_exactly_as_a_run_that_never_names_it():
    plain = _resolve({}).receipt()
    assert _resolve({"config_ngw_scheme": "false"}).receipt() == plain
    assert _resolve({"config_ngw_scheme": ".false."}).receipt() == plain
    assert arwen_ngw.request_from(plain["overrides"]).enabled is False


# Resolving this suite plans its scalar block from the engine's column seam, whose module imports CuPy: on a
# machine without CuPy the selection is refused by name (woof.hex.physics_suites), so these run where CuPy is
# installed (tier 3; no device is needed).
@pytest.mark.gpu
def test_on_is_recorded_and_changes_nothing_else():
    plain = _resolve({}).receipt()
    on = _resolve({"config_ngw_scheme": ".true."}).receipt()
    assert on["overrides"] == {"config_ngw_scheme": True}
    assert {k: v for k, v in on.items() if k != "overrides"} == {k: v for k, v in plain.items() if k != "overrides"}
    request = arwen_ngw.request_from(on["overrides"])
    assert request.enabled and request.tauamp == arwen_ngw.DEFAULT_TAUAMP == 0.13e-3
    amp = _resolve({"config_ngw_scheme": "true", "config_knob_ugwp_tauamp": "1.0e-3"}).receipt()
    assert arwen_ngw.request_from(amp["overrides"]).tauamp == 1.0e-3


def test_refusals_name_the_key():
    from woof.hex.physics_suites import PhysicsSelectionRefusal
    with pytest.raises(PhysicsSelectionRefusal, match="config_knob_ugwp_tauamp"):
        _resolve({"config_knob_ugwp_tauamp": "1e-3"})
    with pytest.raises(PhysicsSelectionRefusal, match="config_knob_ugwp_tauamp"):
        _resolve({"config_ngw_scheme": "true", "config_knob_ugwp_tauamp": "-1"})
    with pytest.raises(PhysicsSelectionRefusal, match="config_ngw_scheme"):
        _resolve({"config_ngw_scheme": "maybe"})
    # The frozen default row composes hex's YSU drag and carries no binding: refused, not run without it.
    with pytest.raises(PhysicsSelectionRefusal, match="wsm6_column"):
        _resolve({"config_ngw_scheme": "true"}, suite=None)


def test_forecast_option_is_the_config_key():
    from woof.hex.forecast_door import bind_ngw_flag, _refuse  # noqa: F401
    args = argparse.Namespace(ngw=True, physics=["config_pbl_scheme=suite"])
    bind_ngw_flag(args)
    assert args.physics == ["config_pbl_scheme=suite", "config_ngw_scheme=true"]
    args = argparse.Namespace(ngw=True, physics=["config_ngw_scheme=.true."])
    bind_ngw_flag(args)
    assert args.physics == ["config_ngw_scheme=.true."]
    off = argparse.Namespace(ngw=False, physics=None)
    bind_ngw_flag(off)
    assert off.physics is None
    with pytest.raises(Exception, match="two values"):
        bind_ngw_flag(argparse.Namespace(ngw=True, physics=["config_ngw_scheme=false"]))


def test_forecast_parser_carries_the_option():
    from woof.hex.cli import build_parser
    parser = build_parser()
    args = parser.parse_args(["forecast", "--ngw", "--physics-suite", "tempo_edmf"])
    assert args.ngw is True
    assert parser.parse_args(["forecast"]).ngw is False


# Resolving this suite plans its scalar block from the engine's column seam, whose module imports CuPy: on a
# machine without CuPy the selection is refused by name (woof.hex.physics_suites), so these run where CuPy is
# installed (tier 3; no device is needed).
@pytest.mark.gpu
def test_namelist_import_admits_the_keys():
    from woof.hex.physics_namelist import read_physics_namelist
    import tempfile
    text = ("&physics\n config_physics_suite = 'tempo_edmf'\n config_ngw_scheme = .true.\n"
            " config_knob_ugwp_tauamp = 0.5e-3\n/\n")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "namelist.atmosphere"
        path.write_text(text)
        imported = read_physics_namelist(path, mesh="global-120km")
    assert not imported.refusals
    assert imported.overrides["config_ngw_scheme"] is True
    assert imported.overrides["config_knob_ugwp_tauamp"] == 0.5e-3


def test_julian_day_is_mpas_calendar():
    from woof.hex.mpasphys.framework_calendar_v842 import PhysicsClock
    start = datetime(2026, 11, 25, 12, tzinfo=timezone.utc)
    clock = PhysicsClock(start="2026-11-25_12:00:00", stop="2026-11-26_12:00:00", dt=150.0)
    for step in range(0, 600, 37):
        while clock.elapsed < step * 150:
            clock.advance()
        assert arwen_ngw.mpas_julian_day(start, step * 150.0).view(np.uint32) == \
            np.float32(clock.calendar_words()["julian"]).view(np.uint32)


def test_request_from_host_receipt():
    assert arwen_ngw.host_request({}).enabled is False
    host = {"physics_resolution": {"overrides": {"config_ngw_scheme": True, "config_knob_ugwp_tauamp": 2e-3}}}
    assert arwen_ngw.host_request(host) == arwen_ngw.NgwRequest(enabled=True, tauamp=2e-3)


def test_limb_table_reads_as_the_port_takes_it():
    try:
        path = arwen_ngw.limb_table_path()
    except Exception as error:  # offline machine without the RRFS tables
        pytest.skip(f"limb table not reachable: {error}")
    limb = arwen_ngw.read_limb_table(path)
    assert limb["ABSMF"].shape == (limb["DAYS"].size, limb["LATS"].size) == (14, 73)
    assert all(value.dtype == np.float32 and value.flags.c_contiguous for value in limb.values())


# ---------------------------------------------------------------- card tier: the tendency

class _Seam:
    def __init__(self, cp, ncol):
        self.cp, self.total = cp, cp.zeros(ncol, dtype=cp.float32)

    def accumulated_precipitation(self):
        return {"RAINC": self.total * 0.25, "RAINNC": self.total * 0.75}


def _reference_columns(nl, nc, top, shear, seed_lat):
    """compare_standalone.py's synthetic columns (the scheme's own replay deck), at ``nl`` levels to ``top``."""
    F = np.float32
    zi = np.broadcast_to(np.linspace(0, top, nl + 1, dtype="f4")[:, None], (nl + 1, nc)).copy()
    z = ((zi[1:] + zi[:-1]) * F(.5)).astype("f4")
    p = (F(101325) * np.exp(-z / F(7000))).astype("f4")
    pi = (F(101325) * np.exp(-zi / F(7000))).astype("f4")
    t = np.maximum(F(190), F(288) - z * F(.004)).astype("f4")
    k = np.arange(nl, dtype="f4")[:, None]
    u = (F(10) + F(shear) * np.sin(k * F(.2) + np.arange(nc, dtype="f4")[None, :])).astype("f4")
    v = (F(-5) + F(shear * .66) * np.cos(k * F(.23) + np.arange(nc, dtype="f4")[None, :])).astype("f4")
    q = (F(.01) * np.exp(-z / F(2000))).astype("f4")
    ex = ((p / F(1e5)) ** F(2 / 7)).astype("f4")
    dzu = np.diff(zi[:, 0]).astype("f4")
    rdzw = (F(1) / dzu).astype("f4")
    lat = np.resize(seed_lat, nc).astype("f4") * F(np.pi / 180)
    return dict(u=u, v=v, t=t, q=q, p=p, ex=ex, pi=pi, z=z, zi=zi, dzu=dzu, rdzw=rdzw, lat=lat)


@pytest.mark.gpu
@pytest.mark.parametrize("nl,top", [(55, 44000.0), (127, 45000.0)])
def test_tendency_against_the_scheme_reference_columns(nl, top):
    import cupy as cp
    from woof.hex.mpasphys import ugwp_ngw_v842 as port

    nc, F = 24, np.float32
    seed = np.array([-89, -60, -45, -41, -31, -30, -15.3, -3, 0, 3, 15, 15.3, 16, 30, 31, 41, 45, 60, 75, 89,
                     10, -10, 25, -25], dtype="f4")
    col = _reference_columns(nl, nc, top, 15.0, seed)
    limb = arwen_ngw.read_limb_table(arwen_ngw.limb_table_path())
    start = datetime(2026, 11, 25, 12, tzinfo=timezone.utc)
    drag = arwen_ngw.ArwenNgwDrag(request=arwen_ngw.NgwRequest(True, 3.0e-3), start_time=start, limb=limb,
                                  limb_path="test")
    seam = _Seam(cp, nc)
    drag.before_phase1(seam, 0.0)
    seam.total = cp.asarray(np.resize(np.array([0, .001, .01, .03, .09, 1], dtype="f4") * F(1.5), nc))
    drag.before_phase1(seam, 150.0)
    drag.before_phase1(seam, 150.0)        # a rolled-back step taken again keeps its boundary pair
    prepared = SimpleNamespace(
        u_p=cp.asarray(col["u"]), v_p=cp.asarray(col["v"]), t_p=cp.asarray(col["t"]),
        species_p={"qv": cp.asarray(col["q"])}, pres_hydd_p=cp.asarray(col["p"]), pi_p=cp.asarray(col["ex"]),
        zmid_p=cp.asarray(col["z"]), pres2_hydd_p=cp.asarray(col["pi"]), z_p=cp.asarray(col["zi"]))
    base = [np.full((nl, nc), F(.00013 * (i + 1)), dtype="f4") for i in range(3)]
    inputs = [cp.asarray(a) for a in base]
    vertical = SimpleNamespace(rdzw=cp.asarray(col["rdzw"]), dzu=cp.asarray(col["dzu"]))
    du, dv, dth = drag.apply(prepared, du=inputs[0], dv=inputs[1], dtheta=inputs[2], dt=150.0, start_seconds=150.0,
                             vertical=vertical, lat_cell=cp.asarray(col["lat"]))
    got = [cp.asnumpy(a) for a in (du, dv, dth)]
    for given, kept in zip(inputs, base):     # the inputs are not written
        assert np.array_equal(cp.asnumpy(given).view(np.uint32), kept.view(np.uint32))
    rain = cp.asnumpy(drag._step_rain(nc, cp))
    assert np.allclose(rain, np.resize(np.array([0, .001, .01, .03, .09, 1], dtype="f4") * F(1.5), nc), rtol=1e-6)
    day = float(arwen_ngw.mpas_julian_day(start, 150.0))
    assert drag.receipt()["calls"] == 1 and drag.receipt()["rain_window_seconds"] == 150.0

    # The reference: the native Fortran oracle (tests/ugwp_ngw_native, built from the pinned UGWP sources) when
    # built, else the port itself on the same arguments.
    work = os.environ.get("MPAS_UGWP_ORACLE_WORK")
    zero = np.zeros(nc, dtype="f4")
    if work and (Path(work) / "native" / "liboracle.so").is_file():
        lib = C.CDLL(str((Path(work) / "native" / "liboracle.so").resolve()))
        native = lib.oracle
        native.restype = None
        native.argtypes = ([C.c_int, C.c_int, C.c_float, C.c_float, C.c_float] + [C.c_void_p] * 6
                           + [C.c_int, C.c_int] + [C.c_void_p] * 24)
        ref = [a.copy() for a in base] + [np.zeros((nl, nc), dtype="f4") for _ in range(4)]
        extra = [np.zeros(nc, dtype="f4"), np.zeros(4 * 58 + 2 * (nl + 1), dtype="f4"),
                 np.zeros((2, nc), dtype="i4"), np.zeros((2, nc), dtype="f4")]
        ptr = lambda a: a.ctypes.data_as(C.c_void_p)  # noqa: E731
        lats, days, tau = limb["LATS"], limb["DAYS"], limb["ABSMF"]
        native(nl, nc, F(150.0), F(3.0e-3), F(day), ptr(col["rdzw"]), ptr(col["dzu"]), ptr(col["lat"]),
               ptr(lats), ptr(days), ptr(tau), lats.size, days.size,
               *[ptr(col[n]) for n in ("u", "v", "t", "q", "p", "ex", "pi", "z", "zi")], ptr(rain), ptr(zero),
               *[ptr(a) for a in ref], ptr(extra[0]), ptr(extra[1]), ptr(extra[2][0]), ptr(extra[2][1]),
               ptr(extra[3][0]), ptr(extra[3][1]))
        expected, source = ref[:3], "native"
    else:
        columns = {"um": prepared.u_p, "vm": prepared.v_p, "tm": prepared.t_p, "qm": prepared.species_p["qv"],
                   "prsl": prepared.pres_hydd_p, "prslk": prepared.pi_p, "zmet": prepared.zmid_p,
                   "prsi": prepared.pres2_hydd_p, "zmeti": prepared.z_p, "lat_r": cp.asarray(col["lat"]),
                   "raincv": cp.asarray(rain), "rainncv": cp.asarray(zero),
                   "rublten": inputs[0], "rvblten": inputs[1], "rthblten": inputs[2]}
        climate = {"rdzw": vertical.rdzw, "dzu": vertical.dzu,
                   **{n: cp.asarray(limb[n]) for n in ("LATS", "DAYS", "ABSMF")}}
        out = port.run(columns, climate, dtp=150.0, amplitude=3.0e-3, day=day)
        expected, source = [cp.asnumpy(a) for a in (out.rublten, out.rvblten, out.rthblten)], "port"
    for name, a, b in zip(("rublten", "rvblten", "rthblten"), expected, got):
        differing = int((a.view(np.uint32) != b.view(np.uint32)).sum())
        assert differing == 0, f"{name}: {differing} words differ from the {source} reference"
    # The drag acts where it should: nonzero rates in the upper half of the columns, finite everywhere, and every
    # row below the scheme's launch level (cires_ugwpv1_module.F: the last nominal level under psrc = 275 hPa, less
    # one) carries the input rates bit for bit.
    added = got[0] - base[0]
    assert np.all(np.isfinite(added)) and np.abs(added[nl // 2:]).max() > 0
    zu = np.empty(nl + 1, dtype=np.float32)
    zu[1] = F(.5) / col["rdzw"][0]
    for level in range(2, nl + 1):
        zu[level] = zu[level - 1] + col["dzu"][level - 1]
    pmb = F(101325) * np.exp(-zu[1:] / F(7000))
    launch = max(int(np.nonzero(pmb > 27500)[0].max()) + 1 - 1, 5)      # one based, as the kernel's ilaunch
    for kept, now in zip(base, got):
        below = slice(0, launch - 1)
        assert np.array_equal(kept[below].view(np.uint32), now[below].view(np.uint32))


def test_mpas_route_runs_the_drag_only_inside_the_ugwp_drag_suite():
    # The premise of the door's --ngw refusal on an MPAS suite route (forecast_door._run_forecast): MPAS turns the
    # non-stationary drag off unless config_gwdo_scheme is bl_ugwp_gwdo (mpas_atmphys_control.F:310-319).
    from woof.hex.mpasphys.driver_v842 import resolve_namelist
    base = "&physics\n config_physics_suite = 'convection_permitting'\n config_ngw_scheme = .true.\n"
    assert not resolve_namelist(base + "/\n").active("ngw")
    assert resolve_namelist(base + " config_gwdo_scheme = 'bl_ugwp_gwdo'\n/\n").active("ngw")


# ---------------------------------------------------------------- CPU tier: the wiring and the refusals

def _begin_step_calls():
    """Every call in PersistentTwoPhaseCudaPhysicsBackendV841.begin_step, by line: (line, dotted name, node)."""
    import ast
    import inspect
    import textwrap
    from woof.hex import cuda_arwen_physics_v841 as module
    source = textwrap.dedent(inspect.getsource(module.PersistentTwoPhaseCudaPhysicsBackendV841.begin_step))
    calls = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            calls.append((node.lineno, ast.unparse(node.func), node))
    return sorted(calls, key=lambda item: item[0]), source


def test_hooks_sit_where_the_drag_runs_in_phase_one():
    # THE BREAKAGE THIS PREVENTS: the two hooks moved or removed (the drag sampling rain after the step's cumulus,
    # added before the orographic drag, or not handed to the raw rates) failed only the x4 source hash.
    import ast
    calls, source = _begin_step_calls()
    lines: dict[str, list[int]] = {}
    for line, name, _ in calls:
        lines.setdefault(name, []).append(line)
    sample, = lines["ngw_drag.before_phase1"]
    apply, = lines["ngw_drag.apply"]
    raw, = lines["CudaRawColumnPhysicsV841"]
    # The rain sample is taken at the step's boundary, before any phase-one work (the surface updates first of all).
    assert sample < min(lines["self._surface_updates.advance"])
    # The drag goes after the orographic drag has produced du/dv (the raw rates' gwdo bookkeeping names it) and
    # before the raw rates are built.
    gwdo_marks = [i + 1 for i, text in enumerate(source.splitlines()) if "raw_dv_is_gwdo_output" in text]
    assert gwdo_marks and max(gwdo_marks) < apply < raw
    # The raw rates take the drag's outputs.
    node = next(n for line, name, n in calls if name == "CudaRawColumnPhysicsV841")
    words = {k.arg: ast.unparse(k.value) for k in node.keywords}
    assert (words["du"], words["dv"], words["dtheta"]) == ("du", "dv", "dtheta")
    targets = [ast.unparse(n.targets[0]) for n in ast.walk(ast.parse(source))
               if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
               and ast.unparse(n.value.func) == "ngw_drag.apply"]
    assert targets == ["(du, dv, dtheta)"]


def test_builder_refuses_the_frozen_row_and_binds_nothing_off():
    from woof.hex.drivers.run_cuda_v841_forecast import _backend_builder
    on = {"physics_backend": "wsm6_column", "physics_resolution": {"overrides": {"config_ngw_scheme": True}}}
    with pytest.raises(ConfigurationRefusal, match="wsm6_column"):
        _backend_builder(on, Path("."))
    assert _backend_builder({"physics_backend": "wsm6_column"}, Path(".")) is None


def test_door_refuses_a_namelist_that_says_off(tmp_path):
    from woof.hex.forecast_door import ForecastDoorRefusal, bind_ngw_flag
    off = tmp_path / "off.atmosphere"
    off.write_text("&physics\n config_physics_suite = 'tempo_edmf'\n CONFIG_NGW_SCHEME = .false.\n/\n")
    with pytest.raises(ForecastDoorRefusal, match="two values"):
        bind_ngw_flag(argparse.Namespace(ngw=True, physics=None, physics_namelist=off))
    on = tmp_path / "on.atmosphere"
    on.write_text("&physics\n config_physics_suite = 'tempo_edmf'\n config_ngw_scheme = .true.\n/\n")
    args = argparse.Namespace(ngw=True, physics=None, physics_namelist=on)
    bind_ngw_flag(args)
    assert args.physics == ["config_ngw_scheme=true"]
    # Off, the namelist is not read here at all.
    untouched = argparse.Namespace(ngw=False, physics=None, physics_namelist=off)
    bind_ngw_flag(untouched)
    assert untouched.physics is None


def test_mpas_route_refusal_is_keyed_on_the_resolved_option():
    # Every spelling of the switch reaches the MPAS route as its resolved option; the refusal reads that, so
    # --physics config_ngw_scheme=true and a namelist's .true. are held as --ngw is.
    from woof.hex.forecast_door import ngw_mpas_route_refusal
    from woof.hex.mpasphys.driver_v842 import resolve_namelist
    base = "&physics\n config_physics_suite = 'convection_permitting'\n"
    assert ngw_mpas_route_refusal(resolve_namelist(base + "/\n")) is None
    assert ngw_mpas_route_refusal(resolve_namelist(base + " config_ngw_scheme = .false.\n/\n")) is None
    refusal = ngw_mpas_route_refusal(resolve_namelist(base + " config_ngw_scheme = .true.\n/\n"))
    assert refusal is not None and "bl_ugwp_gwdo" in refusal
    assert ngw_mpas_route_refusal(resolve_namelist(
        base + " config_ngw_scheme = .true.\n config_gwdo_scheme = 'bl_ugwp_gwdo'\n/\n")) is None


def test_admission_charges_the_drag_store():
    # THE BREAKAGE THIS PREVENTS: a --ngw run at 127 levels was admitted at the bare price (the 7,216 B widest frame),
    # so two same-host ranks on one 32 GB card were admitted and then waited on the store instead of being refused.
    from woof.hex.device_admission import KNOWN_CARDS, WIDEST_LAUNCHED_LOCAL_FRAME_BYTES
    card = KNOWN_CARDS["32gib-170sm"]
    on = {"overrides": {"config_ngw_scheme": True}}
    assert arwen_ngw.admission_bytes(None, 127, card) == 0
    assert arwen_ngw.admission_bytes({"overrides": {}}, 127, card) == 0
    assert arwen_ngw.local_frame_bytes(127) == 35_312          # the run's own device-memory receipt
    one = arwen_ngw.admission_bytes(on, 127, card)
    assert one == (35_312 - WIDEST_LAUNCHED_LOCAL_FRAME_BYTES) * card.resident_threads
    assert 6.5 * 2**30 < one < 7.5 * 2**30                     # the measured store, 8,542 MiB, less the priced frame
    assert arwen_ngw.admission_bytes(on, 127, card, ranks=2) == 2 * one
    frames = [arwen_ngw.local_frame_bytes(n) for n in range(30, 200)]
    assert frames == sorted(frames)
    for levels, frame in arwen_ngw.LOCAL_FRAME_BYTES.items():
        assert arwen_ngw.local_frame_bytes(levels) == frame
    # The one-card door adds the same term to its sum, and nothing when the switch is off.
    from woof.hex.forecast_door import run_allowance_bytes
    model = SimpleNamespace(card=card, levels=127)
    assert run_allowance_bytes(SimpleNamespace(tc_climate=None, model=model, physics_resolution=on)) == one
    assert run_allowance_bytes(SimpleNamespace(tc_climate=None, model=model, physics_resolution=None)) == 0


def test_a_card_holding_several_drag_ranks_is_floored_by_the_measured_member():
    # THE BREAKAGE THIS PREVENTS: two ranks of the 120 km 127-level run with the drag were admitted on a 32 GB card
    # (31,643 MiB free) even with each process's store charged, and ran out of card memory in the first step; two
    # ranks of the 55-level run fit (23,251 MiB measured) and stay admitted.
    from woof.hex.device_admission import KNOWN_CARDS
    card = KNOWN_CARDS["32gib-170sm"]
    on, mib, free = {"overrides": {"config_ngw_scheme": True}}, 2**20, 31_643 * 2**20
    l127 = arwen_ngw.shared_card_floor_bytes(on, 127, 40_962, card, ranks=2)
    assert l127 == int(26_614 * mib) + arwen_ngw.admission_bytes(on, 127, card) and l127 > free
    l55 = arwen_ngw.shared_card_floor_bytes(on, 55, 40_962, card, ranks=2)
    assert l55 == int(14_370 * mib) + arwen_ngw.admission_bytes(on, 55, card) and l55 < free
    assert arwen_ngw.shared_card_floor_bytes(on, 127, 40_962, card, ranks=1) == 0
    assert arwen_ngw.shared_card_floor_bytes(None, 127, 40_962, card, ranks=2) == 0
    assert arwen_ngw.shared_card_floor_bytes(on, 80, 40_962, card, ranks=2) == 0   # no measured run at 80 levels
    # A larger mesh is floored at least by the larger measured run below it; a smaller one scaled by its columns.
    assert arwen_ngw.shared_card_floor_bytes(on, 55, 655_362, card, ranks=2) == \
        int(23_630 * mib) + arwen_ngw.admission_bytes(on, 55, card)
    small = arwen_ngw.shared_card_floor_bytes(on, 127, 10_242, card, ranks=2)
    assert small == int(26_614 * mib * 10_242 / 40_962) + arwen_ngw.admission_bytes(on, 127, card)


# ---------------------------------------------------------------- CPU tier: restart

class _RainSeam:
    """A seam that holds accumulated rain (mm) at a time, as the engine's seam hands it to the drags."""

    def __init__(self, seconds, rainc, rainnc):
        self.elapsed_seconds = float(seconds)
        self._buckets = {"RAINC": np.asarray(rainc, dtype=np.float32), "RAINNC": np.asarray(rainnc, dtype=np.float32)}

    def accumulated_precipitation(self):
        return dict(self._buckets)


def _drags():
    from woof.hex import arwen_gfs_drag
    start = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    ngw = arwen_ngw.ArwenNgwDrag(request=arwen_ngw.NgwRequest(enabled=True, tauamp=arwen_ngw.DEFAULT_TAUAMP),
                                 start_time=start, limb={}, limb_path="")
    gfs = arwen_gfs_drag.ArwenGfsDrag(request=arwen_gfs_drag.GfsDragRequest(enabled=True), mesh_file=Path("mesh"),
                                      cell_area_m2=np.ones(3))
    return ngw, gfs


def _step_rains(ngw, gfs):
    return ngw._step_rain(3, np), gfs._step_rain_m(3, np, np.float32)


def test_a_restart_gives_the_drags_the_rain_of_the_continuous_step():
    # THE BREAKAGE THIS PREVENTS: a checkpoint did not carry the drags' last rain boundary, so the first drag call
    # after a restart saw no rain where the continuous run saw the previous step's, and a restarted run with --ngw or
    # gfs_v17_drag differed from the continuous one from that step on, in its raining columns.
    totals = {0.0: ([0, 0, 0], [0, 0, 0]), 600.0: ([1, 0, 2], [0, 3, 1]), 1200.0: ([4, 0, 2], [1, 3, 9])}
    ngw, gfs = _drags()
    continuous = SimpleNamespace(_ngw_drag=ngw, _gfs_v17_drag=gfs)
    for seconds in (0.0, 600.0):
        for drag in (ngw, gfs):
            drag.before_phase1(_RainSeam(seconds, *totals[seconds]), seconds)
    # The checkpoint at 1200 s is written at the boundary after the step that began at 600 s.
    continuous._seam = _RainSeam(1200.0, *totals[1200.0])
    payload = arwen_ngw.restart_payload(continuous)
    assert set(payload) == {arwen_ngw.RESTART_KEY}
    assert set(payload[arwen_ngw.RESTART_KEY]) == {"ngw", "gfs_v17_drag"}
    for drag in (ngw, gfs):
        drag.before_phase1(continuous._seam, 1200.0)
    expected = _step_rains(ngw, gfs)
    np.testing.assert_array_equal(expected[0], np.float32([4, 0, 8]))

    fresh_ngw, fresh_gfs = _drags()
    restarted = SimpleNamespace(_ngw_drag=fresh_ngw, _gfs_v17_drag=fresh_gfs, _seam=_RainSeam(1200.0, *totals[1200.0]))
    arwen_ngw.restore_payload(restarted, payload, cp=np)
    for drag in (fresh_ngw, fresh_gfs):
        drag.before_phase1(restarted._seam, 1200.0)
    got = _step_rains(fresh_ngw, fresh_gfs)
    for a, b in zip(got, expected):
        np.testing.assert_array_equal(a, b)
    assert fresh_ngw._rain_seconds == ngw._rain_seconds == 600.0


def test_a_checkpoint_without_the_boundary_resumes_as_a_start_and_a_wrong_one_is_refused():
    ngw, gfs = _drags()
    seam = _RainSeam(1200.0, [4, 0, 2], [1, 3, 9])
    backend = SimpleNamespace(_ngw_drag=ngw, _gfs_v17_drag=None, _seam=seam)
    # No drag attached: the payload carries nothing, so a run without the drag writes the checkpoint it always did.
    assert arwen_ngw.restart_payload(SimpleNamespace(_seam=seam)) == {}
    # Before the drag's first step there is no boundary yet.
    assert arwen_ngw.restart_payload(backend) == {arwen_ngw.RESTART_KEY: {"ngw": None}}
    arwen_ngw.restore_payload(backend, {}, cp=np)
    ngw.before_phase1(seam, 1200.0)
    assert not ngw._step_rain(3, np).any() and ngw._rain_seconds is None
    with pytest.raises(ValueError, match="does not match"):
        arwen_ngw.restore_payload(backend, {arwen_ngw.RESTART_KEY: {"ngw": {"seconds": 600.0,
                                                                            "rain_mm": np.zeros(5, np.float32)}}},
                                  cp=np)
    with pytest.raises(ValueError, match="after the checkpoint"):
        arwen_ngw.restore_payload(backend, {arwen_ngw.RESTART_KEY: {"ngw": {"seconds": 1800.0,
                                                                            "rain_mm": np.zeros(3, np.float32)}}},
                                  cp=np)


def test_the_backend_checkpoint_carries_and_restores_the_boundary():
    # The backend writes the drags' boundary beside its other restart parts and reads it back after the seam.
    import inspect
    import textwrap
    from woof.hex import cuda_arwen_physics_v841 as module
    cls = module.PersistentTwoPhaseCudaPhysicsBackendV841
    ngw, _ = _drags()
    ngw.before_phase1(_RainSeam(600.0, [1, 0, 2], [0, 3, 1]), 600.0)

    class _Seam:
        def export_state(self):
            return {"identity": {}, "arrays": {}, "scalars": {}}

    fake = SimpleNamespace(_phase="boundary", _poll_or_drain_health_ledger=lambda drain: None,
                           _lagged_diabatic_theta=None, _restart_identity=lambda: {"id": 1}, _seam=_Seam(),
                           _gwdo_calls=0, _ngw_drag=ngw)
    state = cls.restart_state(fake)
    boundary = state[arwen_ngw.RESTART_KEY]["ngw"]
    assert boundary["seconds"] == 600.0
    np.testing.assert_array_equal(boundary["rain_mm"], np.float32([1, 3, 3]))
    del fake._ngw_drag
    assert arwen_ngw.RESTART_KEY not in cls.restart_state(fake)
    restore = textwrap.dedent(inspect.getsource(cls.restore_restart_state))
    assert "arwen_ngw.restore_payload(self, payload" in restore
    assert restore.index("fresh.restore_state(seam)") < restore.index("arwen_ngw.restore_payload(self, payload")

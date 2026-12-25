# SPDX-License-Identifier: Apache-2.0
"""``woof sensitivity``: the gradient of a measure of the end state with respect to the start.

    woof sensitivity storm32 --steps 6 --measure thp:5-12,10-22,10-22 --out sens.npz

The measure J is the mean of FIELD over the box (levels k0-k1, rows j0-j1,
columns i0-i1, inclusive; the whole field when no box is given) after
``steps`` engine steps.  The output holds dJ/dx at the window start for every
prognostic field (``g_<field>``), the start fields themselves (``x_<field>``),
J, and a JSON header (``__meta__``) with the case, steps and versions.

On the large-eddy cases (``les-*``) the opt-in stabilisers of
``woof.ad.regional.les`` can be passed (``--sgs-k held``, ``--eddy-viscosity``,
``--filter6``, ``--lowpass``, ``--damping``); the gradient is then approximate,
and the header's ``approximate`` names what was on.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np

__all__ = ["parse_measure", "sensitivity", "check_wrfinput"]


#: The price of a window, read on real domains (docs/adjoint.md, "The price").  The card holds the tapes and one step: one
#: recorded step of storm192 (192 x 192 x 50, 1,843,200 cells) took 31.4 GB of it in double and 22.3 GB in single, one of
#: the 400 x 400 x 49 storm (7,840,000 cells) 66.9 GB in double.  Below storm192 the tapes are smaller too: CARD_SMALL.
CARD_FIXED = {"f64": 20.5e9, "f32": 14.6e9}
CARD_PER_CELL = {"f64": 5.92e3, "f32": 4.2e3}
CARD_SMALL = {"f64": (8.0e9, 1.8e4), "f32": (6.0e9, 2.0e4)}
#: What a further recorded step leaves on the card for good, bytes and bytes a cell: the arrays the engine made anew and the
#: copies under 64 kB.  storm32 recorded whole held 1.69, 1.74 and 1.79 GB at 1, 4 and 8 steps.  Its recorded inputs go to host
#: memory once :func:`kept_on_card` bytes of them are on the card.
CARD_STEP, CARD_STEP_PER_CELL = 6.0e6, 200.0
#: Host memory, bytes a cell: the recorded inputs of a step, what a radiation call adds to them, and one stored state.
#: storm32: 103 MB a step and 195 MB for the call; the 400 x 400 x 49 storm: 65 GB for one step with the call and 97 GB with
#: two stored states beside it.
HOST_PER_CELL, HOST_RADIATION_PER_CELL, STATE_PER_CELL = 2.9e3, 5.4e3, 2.0e3
#: Seconds of a window step on a free host with a free card: the host's own work whatever the domain, and a cell's.  6 steps
#: of storm192 with 2 stored states took 45.2 s in double, 15.3 s in single; of storm32's step the host's work is 0.5 s.
STEP_SECONDS = 0.5
SECONDS_PER_CELL_STEP = {"f64": (45.2 / 6 - STEP_SECONDS) / 1843200, "f32": (15.3 / 6 - STEP_SECONDS) / 1843200}


def kept_on_card(inputs: float) -> float:
    """How many of the window's recorded input bytes stay on the card (``WOOF_AD_REGIONAL_TAPE_CARD_GB``, 2 GB)."""
    return min(float(inputs), 1e9 * float(os.environ.get("WOOF_AD_REGIONAL_TAPE_CARD_GB", "2")))


def radiation_calls(steps: int, dt: float, radt_minutes: float) -> int:
    """How many of the window's steps call radiation (the first one does)."""
    if radt_minutes <= 0.0 or dt <= 0.0:
        return int(steps)
    return min(int(steps), 1 + int((int(steps) - 1) * float(dt) / (60.0 * float(radt_minutes))))


def price(cells: int, steps: int, precision: str, slots: int | None, radiation: int | None = None) -> dict:
    """What a window costs before it runs: bytes of the card and of host memory, and seconds (see above).

    ``radiation`` is the number of its steps that call radiation (:func:`radiation_calls`); every step when not given.

    THE BREAKAGE THIS PREVENTS: the recorded inputs of a window leave the card as it runs, and the price still charged them to
    it, and to every step the inputs of a radiation call: 100 steps of 112,896 cells were priced at 62 GB of the card and held
    11, at 94 GB of host memory where they need 34, and at 16 s because the host's own work of a step was left out."""
    recorded = int(steps) if slots is None else 1
    calls = int(steps) if radiation is None else int(radiation)
    first = min(CARD_FIXED[precision] + CARD_PER_CELL[precision] * cells,
                CARD_SMALL[precision][0] + CARD_SMALL[precision][1] * cells)
    inputs = cells * (HOST_PER_CELL * recorded + HOST_RADIATION_PER_CELL * max(1, min(calls, recorded)))
    stay = kept_on_card(inputs) - kept_on_card(cells * (HOST_PER_CELL + HOST_RADIATION_PER_CELL))
    return {"card_bytes": first + stay + (recorded - 1) * (CARD_STEP + CARD_STEP_PER_CELL * cells),
            "host_bytes": inputs + cells * STATE_PER_CELL * (slots or 0),
            "seconds": (STEP_SECONDS + SECONDS_PER_CELL_STEP[precision] * cells) * int(steps), "precision": precision,
            "slots": slots, "cells": int(cells), "steps": int(steps)}


#: A process that gets less of a processor than this over the busy probe is on a shared host.
FREE_SHARE = 0.9


def load_words(load: float, processors: int, share: float | None = None) -> str:
    """The clause the price adds on a host whose processors are shared ("" on a free host).

    ``share`` is the part of one processor this process got over a short busy probe (``warm.cpu_share``); the slowdown
    named is its inverse, or the load over the processors when no probe was made.

    THE BREAKAGE THIS PREVENTS: the fitted seconds are those of a host with free processors; on the four-card machine
    at a load of 177 to 289 of 96 a six-step storm192 window priced at 15 s took 856 s and 1,658 s, and the price said
    nothing of the load.  The recording runs on the host's processors between the card's kernels, so it slows with them.
    """
    shared = processors > 0 and load > processors
    if share is not None:
        shared = shared or share < FREE_SHARE
    if not shared:
        return ""
    slow = (1.0 / max(share, 1e-3)) if share is not None and share < FREE_SHARE else load / max(processors, 1)
    probe = "" if share is None else f"; this process got {share:.0%} of a processor in a short probe"
    return (f"; the seconds are for a host with free processors, and this one's are shared (load {load:.0f} of "
            f"{processors}{probe}), so the window may run up to about {max(slow, 1.0):.1f} times slower")


#: A launch that takes longer than this to come back, seconds, waits for other work on the card (a free card: 1e-5).
FREE_WAIT = 1.0e-4


def card_words(wait: float | None) -> str:
    """The clause the price adds on a card with other work on it ("" on a free one); ``wait`` is ``warm.card_wait``'s."""
    if wait is None or wait < FREE_WAIT:
        return ""
    return (f"; the seconds are for a free card, and other work is on this one (a launch comes back after "
            f"{1e3 * wait:.1f} ms, on a free card after 0.01), so the window takes several times longer")


def pace_line(total: float, said: float) -> str | None:
    """What a window takes at its own pace, ``total`` seconds, where that is half as much again as was ``said``.

    THE BREAKAGE THIS PREVENTS: a 100-step window priced at 16 s took 819 s on a machine shared with other work, and
    nothing was said until it ended."""
    if total < 1.5 * float(said):
        return None
    words = f"{total:.0f} s" if total < 120.0 else f"{total / 60.0:.0f} minutes"
    return f"slower than priced: at its pace so far the window takes about {words}"


def choose_slots(cells: int, steps: int, precision: str, slots: int | None, card_bytes: int,
                 load: tuple | None = None, *, host_bytes: int | None = None, radiation: int | None = None,
                 wait: float | None = None) -> tuple:
    """(slots, the line that prices the window, its price): stored states chosen when the whole window would not fit.

    THE BREAKAGE THIS PREVENTS: a window asked for without ``--slots`` recorded every step and ran out of memory after
    minutes on a 400 x 400 x 49 domain, with nothing said before it ran.  The recorded inputs go to host memory, so the
    host's free memory (``host_bytes``) decides as well as the card's.
    ``load`` is (the host's 1-minute load, its processors): a shared host is named (:func:`load_words`), and so is a
    shared card (``wait``, :func:`card_words`).
    """
    import math
    gb = 1.0e9
    chosen = slots
    note = ""
    whole = price(cells, steps, precision, None, radiation)
    over_card = whole["card_bytes"] > 0.9 * card_bytes
    over_host = host_bytes is not None and whole["host_bytes"] > 0.9 * host_bytes
    if slots is None and int(steps) > 1 and (over_card or over_host):
        chosen = max(1, min(int(steps) - 1, max(2, math.ceil(math.log2(int(steps))) + 1)))
        what = (f"{whole['card_bytes'] / gb:.0f} GB of the card" if over_card else
                f"{whole['host_bytes'] / gb:.0f} GB of host memory, of which {host_bytes / gb:.0f} GB are free")
        note = (f"; recording all {int(steps)} steps would take about {what}, so it keeps {chosen} "
                f"stored states in host memory and recomputes the rest (--slots {chosen})")
    p = price(cells, steps, precision, chosen, radiation)
    fits = "" if p["card_bytes"] <= card_bytes else (
        f". That is more than this card's {card_bytes / gb:.0f} GB: one recorded step does not fit; use a card with "
        "more memory or a smaller domain")
    if not fits and host_bytes is not None and p["host_bytes"] > host_bytes:
        fits = (f". That is more host memory than the {host_bytes / gb:.0f} GB free here: use fewer steps, a smaller domain or a "
                "machine with more memory")
    line = (f"price: a {int(steps)}-step window of {cells:,} cells takes about {p['card_bytes'] / gb:.0f} GB of the "
            f"card, {p['host_bytes'] / gb:.0f} GB of host memory and {max(1, round(p['seconds']))} s in "
            f"{'single' if precision == 'f32' else 'double'} precision (fitted to the recorded real domains, with its "
            f"derivative kernels compiled){note}{load_words(*load) if load else ''}{card_words(wait)}{fits}")
    return chosen, line, p


def compile_line(warmed: dict) -> str | None:
    """The line that says what compiling the window's derivative kernels took (None when every unit was cached)."""
    if not warmed["compiled"]:
        return None
    return (f"compiled the window's {warmed['units']} derivative kernel units ({warmed['compiled']} new in the "
            f"kernel cache) in {warmed['seconds']:.0f} s, {warmed['workers']} at a time (one after another they "
            f"took {warmed['serial_seconds']:.0f} s); later windows read them from the cache")


def check_wrfinput(folder) -> dict:
    """Read a WRF-style real-data start folder on the CPU and refuse, by name, what the adjoint cannot take.

    The folder is resolved as ``woof run --wrfinput DIR --rrtmg-variant
    rte-rrtmgp`` resolves it (no field is decoded and the card is not
    touched), so the door's own refusals (unsupported packages, a grid the
    namelist and the files disagree about, a run longer than the boundaries)
    come first.  Then, each raising :class:`RefusedOption`:

    - more than one domain with ``feedback = 1``: the adjoint records the root
      domain only, and a nest's feedback into it would be a forward step with
      no derivative.  With ``feedback = 0`` (one-way, the default) d01 does not
      depend on its nests, so d01 runs alone with one log line;
    - a warm start (``wrfrst``): this door restores the real.exe start, so a
      restart's state would be silently replaced by the cold one;
    - any option outside the supported suite (``suite.check_config``).

    Returns the domain's shape and steps for the command's first line.
    """
    import pathlib
    from woof.ad.regional.suite import RefusedOption, check_config
    from woof.wrfinput_door import resolve_wrfinput_run
    folder = pathlib.Path(folder)
    if not folder.is_dir():
        raise RefusedOption(f"--wrfinput {folder}: no such folder (a WRF real-data start folder holds "
                            "wrfinput_d01, wrfbdy_d01 and namelist.input)")
    run = resolve_wrfinput_run(folder, rrtmg_variant="rte-rrtmgp")
    domains = list(run.experiment.domains)
    if len(domains) != 1:
        feedback = int(getattr(run.experiment, "feedback", 0) or 0)
        if feedback:
            raise RefusedOption(f"{folder} has {len(domains)} domains with feedback = {feedback}: the regional "
                                "adjoint records the root domain only, and a nest's feedback into it has no "
                                "derivative (set feedback = 0, or give a folder with d01 alone)")
        print(f"woof adjoint: {folder} has {len(domains)} domains with feedback = 0 (one-way nesting): d01 does "
              f"not depend on its nests, so d01 runs alone and nests d02..d{len(domains):02d} are not run",
              file=sys.stderr, flush=True)
    if run.restart_paths is not None:
        raise RefusedOption(f"{folder} is a warm start (wrfrst): the adjoint door restores the real.exe start "
                            "(wrfinput_d01) only, so a restart's state would be replaced by the cold one")
    cfg = domains[0].run
    check_config(cfg)
    return {"folder": str(run.directory), "nx": int(cfg.nx), "ny": int(cfg.ny), "nz": int(cfg.nz),
            "dx": float(cfg.dx), "dt": float(cfg.dt), "radt_minutes": float(getattr(cfg, "radt", 0.0) or 0.0),
            "start": str(getattr(run.experiment, "start_time", ""))}


def parse_measure(text: str, shape: tuple[int, ...]):
    """'thp' or 'thp:k0-k1,j0-j1,i0-i1' -> (field, index tuple of slices)."""
    m = re.fullmatch(r"([a-z0-9_]+)(?::(.+))?", text.strip())
    if not m:
        raise ValueError(f"cannot read the measure {text!r}: expected FIELD or FIELD:k0-k1,j0-j1,i0-i1")
    field, box = m.group(1), m.group(2)
    if box is None:
        return field, tuple(slice(None) for _ in shape)
    parts = box.split(",")
    if len(parts) != len(shape):
        raise ValueError(f"the box of {field} needs {len(shape)} ranges (its shape is {shape})")
    sl = []
    for p, n in zip(parts, shape):
        a, _, b = p.partition("-")
        lo, hi = int(a), int(b or a)
        if not (0 <= lo <= hi < n):
            raise ValueError(f"range {p} is outside 0..{n - 1}")
        sl.append(slice(lo, hi + 1))
    return field, tuple(sl)


def inert_options(regularisation, cfg) -> list[str]:
    """The derivative-only options asked for that have nothing to act on in this case.

    ``--diff6-limiter-width`` smooths the limiter of the monotonic 6th-order
    filter (``diff_6th_opt = 2``).  On a case that runs without it (the
    ``wrf-real`` start has ``diff_6th_opt = 0``) the option leaves every word
    of the gradient as it was, and the run said nothing about it, so a user
    reading two identical gradients could not tell why.
    """

    out = []
    width = float(getattr(regularisation, "diff6_limiter_width", 0.0) or 0.0) if regularisation else 0.0
    sixth = int(getattr(cfg, "diff_6th_opt", 0) or 0)
    if width > 0.0 and sixth != 2:
        out.append(f"--diff6-limiter-width {width:g} has nothing to act on: this case runs diff_6th_opt = "
                   f"{sixth} and the limiter it smooths is diff_6th_opt = 2's, so the gradient is the exact one")
    trace = float(getattr(regularisation, "trace_ice", 0.0) or 0.0) if regularisation else 0.0
    scheme = int(getattr(cfg, "mp_physics", 0) or 0)
    if trace > 0.0 and scheme != 8:
        out.append(f"--trace-ice {trace:g} has nothing to act on: this case runs mp_physics = {scheme} and the option "
                   "belongs to Thompson (mp_physics = 8), so the gradient is the exact one")
    return out


def _latlon(case: str):
    """(latitude, longitude) of each column of a real case's domain, from its ``wrfinput_d01``; None for a built-in box."""
    from woof.ad.regional.cases import CASES, parse_real_case, real_case_folder
    real = parse_real_case(case)
    folder = real[0] if real is not None else (real_case_folder(CASES[case].wrf) if CASES[case].wrf else None)
    if folder is None:
        return None
    import netCDF4
    from woof.io.netcdf_serialization import netcdf4_session
    with netcdf4_session(), netCDF4.Dataset(f"{folder}/wrfinput_d01") as nc:
        return np.asarray(nc["XLAT"][0], dtype=np.float64), np.asarray(nc["XLONG"][0], dtype=np.float64)


def _window_end(case: str, steps: int, dt: float):
    """The valid time of the window's end on a real case (its start folder's start, the spin-up and the window)."""
    import datetime as _dt
    import netCDF4
    from woof.io.netcdf_serialization import netcdf4_session
    from woof.ad.regional.cases import CASES, parse_real_case, real_case_folder
    real = parse_real_case(case)
    folder, spinup = real if real is not None else (real_case_folder(CASES[case].wrf), CASES[case].spinup)
    with netcdf4_session(), netCDF4.Dataset(f"{folder}/wrfinput_d01") as nc:
        start = _dt.datetime.strptime(str(nc.getncattr("START_DATE")), "%Y-%m-%d_%H:%M:%S")
    return start.replace(tzinfo=_dt.timezone.utc) + _dt.timedelta(seconds=(int(spinup) + int(steps)) * float(dt))


def draw_maps(result: dict, out_dir) -> tuple[list, str | None]:
    """Maps of a sensitivity (``maps.effects`` of its gradients, the measured quantity at the end): (PNGs, why none)."""
    import pathlib
    from woof.ad.regional import maps
    m = result["meta"]
    plan = result.get("map_plan")
    if plan is None:
        return [], "maps need a real domain (latitudes and longitudes): this case is a built-in box"
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    planes = maps.effects(result["gradients"], plan["height_agl"], plan["dx"])
    source = maps.write_netcdf(out_dir / "sensitivity.nc", planes, plan["measured"], plan["measure"], plan["lat"],
                               plan["lon"], plan["valid"], source=f"woof {m['woof']} sensitivity, {m['case']}")
    return maps.draw(source, plan["measure"], plan["measure"].area, plan["valid"], out_dir, plan["dx"])


def sensitivity(case: str, steps: int | None, measure: str, *, slots: int | None = None,
                regularisation=None, held=None, checkpoints: str = "card", allow_unproven_arch: bool = False,
                held_radiation: str = "allow", precision: str | None = None, check: bool = True,
                minutes: float | None = None, at=None, radius_km: float = 25.0, box=None, maps: bool = False,
                default_trace_ice: bool = False, **stabilisers) -> dict:
    """dJ/dx at the window start of ``case`` for the measure (see the module text).

    ``regularisation``: a :class:`woof.ad.regional.Regularisation` (experimental,
    derivative-only options; None is the exact derivative).  ``default_trace_ice``: the amount of ice was not asked
    for, so a case with Thompson takes ``options.sensitivity_default``'s (what the command does).  ``held`` names held
    switches (``Adjoint``'s ``pbl_top`` ... ``radiation``; an approximate derivative); None or ``()`` holds
    nothing.  ``check`` runs the engine again from the start moved along the
    gradient, both ways, and says how far the gradient predicts the forecast's change over this window
    (``woof.ad.regional.trust``; ``meta["trust"]``).  ``checkpoints`` is where ``slots`` keeps its stored states.
    ``precision`` is the derivative's arithmetic (``woof.ad.regional.precision``;
    ``"auto"``, ``"f32"`` or ``"f64"``; None is ``WOOF_AD_GRAD_PREC``, then ``"auto"``).
    ``measure`` is a prognostic field (``thp``, ``qv`` ..., with index ranges ``FIELD:k0-k1,j0-j1,i0-i1``) or what a
    forecaster asks about (``woof.ad.regional.measures``: ``rain``, ``t2``, ``q2``, ``u10``, ``v10``, ``wind10``,
    ``gust``, ``refl``, with ranges ``NAME:j0-j1,i0-i1``).  ``at`` (latitude, longitude) with ``radius_km``, or
    ``box`` (south, north, west, east), averages it over a place instead, on a real domain.  ``minutes`` gives the
    window in minutes instead of ``steps``.  ``maps`` keeps what :func:`draw_maps` needs (a real domain).
    ``stabilisers`` are the large-eddy cases' (``sgs_k``, ``eddy_viscosity``,
    ``filter6``, ``lowpass``, ``damping``; ``woof.ad.regional.les``).
    ``allow_unproven_arch``: run on a card architecture the derivative kernels were
    not proven on (refused by name otherwise; ``woof.ad.regional.proven``).
    A large-eddy case also needs the ``les`` family proven on this card; it is
    refused by name before it is built otherwise.
    """
    from woof.ad.regional.suite import HELD_SWITCHES, refuse_held_limiter_alone
    unknown = sorted(set(held or ()) - set(HELD_SWITCHES))
    if unknown:
        raise ValueError(f"no held switch {unknown}: the switches are {', '.join(HELD_SWITCHES)}")
    refuse_held_limiter_alone(held)
    unknown = sorted(set(stabilisers) - {"sgs_k", "eddy_viscosity", "filter6", "lowpass", "damping"})
    if unknown:
        raise ValueError(f"no large-eddy stabiliser {unknown}: they are sgs_k, eddy_viscosity, filter6, "
                         "lowpass, damping")
    from woof.ad.regional import session as _session
    from woof.ad.regional.cases import CASES, case_config
    if case in CASES and CASES[case].les:
        from woof.ad.regional import les as _les
        _cfg = case_config(CASES[case])
        if measure.split(":")[0] == "qr" and int(getattr(_cfg, "mp_physics", 0)) == 1:
            _les.note_rain_water()        # one line, before the case is built
        _session.require_proven_families(case_config(CASES[case]), allow_unproven_arch=allow_unproven_arch)
    from woof.ad.regional import session
    from woof.ad.regional.cases import build_case
    session.attach(allow_unproven_arch=allow_unproven_arch)
    import cupy as cp
    import woof

    t0 = time.time()
    state, cfg = build_case(case)
    if default_trace_ice:
        from woof.ad.regional.options import sensitivity_default
        regularisation = sensitivity_default(regularisation, cfg)
        if regularisation.trace_ice:
            print(f"note: Thompson's derivative to traces of cloud ice is taken at {regularisation.trace_ice:g} kg/kg "
                  "(--trace-ice 0 is the exact one, which can grow without bound over long moist windows; "
                  "docs/adjoint.md, 'Long moist windows')", file=sys.stderr, flush=True)
    inert = inert_options(regularisation, cfg)
    for text in inert:
        print(f"note: {text}", file=sys.stderr, flush=True)
    x0 = {f: session.get_field(state, f).get().copy() for f in session.state_fields(state)}
    from woof.ad.regional import measures as _measures
    if steps is None:
        if minutes is None:
            raise ValueError("give the window as steps or minutes")
        steps = _measures.steps_for(float(minutes), float(cfg.dt))
    name = measure.split(":")[0].strip()
    meas = None
    if name in _measures.QUANTITIES or at is not None or box is not None:
        shapes = {f: x0[f].shape for f in x0}
        shapes.update({q: x0["thp"].shape[-2:] for q in _measures.QUANTITIES})
        mname, ranges = _measures.parse(measure, shapes)
        area = None
        if at is not None or box is not None:
            ll = _latlon(case)
            if ll is None:
                raise ValueError(f"{case} has no latitudes and longitudes (a built-in box): give the area as index "
                                 "ranges in --measure")
            area = _measures.area_from_place(*ll, at=at, radius_km=radius_km, box=box)
        meas = _measures.Measure(mname, shapes[mname], box=ranges, area=area)
        meas.start(state)
        field, w = mname, meas.weight
    else:
        field, box_ = parse_measure(measure, x0[name].shape if name in x0 else ())
        if field not in x0:
            raise ValueError(f"{field!r} is not a prognostic field of the regional adjoint "
                             f"({', '.join(x0)}), nor one of {_measures.names()}")
        w = np.zeros(x0[field].shape)
        w[box_] = 1.0
        w /= float(w.sum())
    held = tuple(held or ())
    price_line = None
    from woof.ad.regional import les as _les_cfg
    warmed = None
    if not _les_cfg.is_les(cfg):          # the large-eddy rows have their own price (les.checkpoint_memory)
        from woof.ad.regional import warm
        from woof.core.preflight import host_available_bytes
        cells = int(cfg.nz) * int(cfg.ny) * int(cfg.nx)
        prec = session.gradient_precision(precision)
        warmed = warm.compile_derivatives(cfg, prec, held)
        line = compile_line(warmed)
        if line:
            print(line, file=sys.stderr, flush=True)
        slots, price_line, priced = choose_slots(
            cells, int(steps), prec, slots, int(cp.cuda.Device().mem_info[1]), load=warm.host_load(),
            host_bytes=host_available_bytes(), wait=warm.card_wait(),
            radiation=radiation_calls(int(steps), float(cfg.dt), float(getattr(cfg, "radt", 0.0) or 0.0)))
        print(price_line, file=sys.stderr, flush=True)
    t_window = time.time()
    slot = None
    if check:
        from woof.ad.regional.cases import StateCheckpointSlot
        slot = StateCheckpointSlot(host=True)
        slot.save(state)
    adj = session.Adjoint(state, cfg, regularisation=regularisation, checkpoints=checkpoints,
                          allow_unproven_arch=allow_unproven_arch, held_radiation=held_radiation,
                          precision=precision, **{h: "held" for h in held}, **stabilisers)
    if price_line is not None:
        def pace(total, said=[priced["seconds"]]):
            line = pace_line(total, said[0])
            if line:
                said[0] = total
                print(line, file=sys.stderr, flush=True)
        adj.on_pace = pace
    grads = adj.gradient(int(steps), meas.seeds if meas is not None else {field: w}, slots=slots)
    if price_line is not None:
        print(f"the window took {time.time() - t_window:.0f} s", file=sys.stderr, flush=True)
    if meas is not None:
        j_end = meas.value(adj.state)
    else:
        j_end = float(np.sum(session.get_field(adj.state, field).get().astype(np.float64) * w))
    meta = {"case": case, "steps": int(steps), "measure": measure, "J": j_end,
            "minutes": int(steps) * float(cfg.dt) / 60.0,
            "woof": woof.__version__, "cupy": cp.__version__,
            "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "checkpoint_slots": slots, "seconds": time.time() - t0, "price": price_line,
            "window_seconds": time.time() - t_window,
            "compile": None if warmed is None else {k: warmed[k] for k in ("seconds", "units", "compiled", "workers",
                                                                           "serial_seconds")},
            "pool_bytes": int(cp.get_default_memory_pool().total_bytes()),
            "regularisation": adj.regularisation.as_dict(), **adj.info}
    if inert:
        meta["inert_options"] = inert
    if slot is not None:
        from woof.ad.regional import trust
        wd = cp.asarray(w)
        t1 = time.time()
        meta["trust"] = trust.check(adj.state, cfg, slot, int(steps), grads, x0,
                                    meas.value if meas is not None else
                                    (lambda st: float(cp.sum(session.get_field(st, field).astype(cp.float64) * wd))),
                                    meta["J"], trace_ice=adj.regularisation.trace_ice)
        meta["trust"]["seconds"] = time.time() - t1
        slot.release()
    if meas is not None:
        meta["measure_words"] = f"{meas.words} ({meas.unit})" + (f", {meas.area.words}" if meas.area else "")
    map_plan = None
    ll = _latlon(case) if maps else None
    if ll is not None:
        st = adj.state
        phb = st.phb.astype(cp.float64)
        z_w = ((phb if phb.ndim == 3 else phb[:, None, None]) + st.php.astype(cp.float64)) / 9.81
        shown = meas if meas is not None else _measures.Measure(field, x0[field].shape)
        map_plan = {"lat": ll[0], "lon": ll[1], "dx": float(cfg.dx), "valid": _window_end(case, steps, cfg.dt),
                    "height_agl": (0.5 * (z_w[:-1] + z_w[1:]) - z_w[0]).get(), "measure": shown,
                    "measured": meas.field(st).get() if meas is not None and len(meas.shape) == 2 else None}
    if held:
        text = "held switches: " + ", ".join(held) + " (docs/adjoint.md, 'Held switches')"
        # with large-eddy stabilisers on as well, adj.info["approximate"] names them; keep both
        meta["approximate"] = ({**adj.info["approximate"], "held_switches": text} if adj.info.get("approximate")
                               else text)
    out = {"meta": meta, "gradients": {f: v.get() for f, v in grads.items()}, "start": x0}
    if maps:
        out["map_plan"] = map_plan                # draw_maps reads it
    return out


def write(result: dict, path) -> None:
    np.savez(path, __meta__=json.dumps(result["meta"]),
             **{"g_" + f: v for f, v in result["gradients"].items()},
             **{"x_" + f: v for f, v in result["start"].items()})

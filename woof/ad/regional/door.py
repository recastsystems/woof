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
import re
import sys
import time

import numpy as np

__all__ = ["parse_measure", "sensitivity", "check_wrfinput"]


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
    return out


def sensitivity(case: str, steps: int, measure: str, *, slots: int | None = None,
                regularisation=None, held=(), checkpoints: str = "card", allow_unproven_arch: bool = False,
                held_radiation: str = "allow", precision: str | None = None, **stabilisers) -> dict:
    """dJ/dx at the window start of ``case`` for the measure (see the module text).

    ``regularisation``: a :class:`woof.ad.regional.Regularisation` (experimental,
    derivative-only options; None is the exact derivative).  ``held`` names held
    switches (``Adjoint``'s ``pbl_top`` ... ``radiation``; experimental, an
    approximate derivative); ``checkpoints`` is where ``slots`` keeps its stored states.
    ``precision`` is the derivative's arithmetic (``woof.ad.regional.precision``;
    experimental: ``"f32"`` or ``"auto"``; None is ``WOOF_AD_GRAD_PREC``, then ``"f64"``).
    ``stabilisers`` are the large-eddy cases' (``sgs_k``, ``eddy_viscosity``,
    ``filter6``, ``lowpass``, ``damping``; ``woof.ad.regional.les``).
    ``allow_unproven_arch``: run on a card architecture the derivative kernels were
    not proven on (refused by name otherwise; ``woof.ad.regional.proven``).
    A large-eddy case also needs the ``les`` family proven on this card; it is
    refused by name before it is built otherwise.
    """
    from woof.ad.regional.suite import HELD_SWITCHES
    unknown = sorted(set(held) - set(HELD_SWITCHES))
    if unknown:
        raise ValueError(f"no held switch {unknown}: the switches are {', '.join(HELD_SWITCHES)}")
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
    inert = inert_options(regularisation, cfg)
    for text in inert:
        print(f"note: {text}", file=sys.stderr, flush=True)
    x0 = {f: session.get_field(state, f).get().copy() for f in session.state_fields(state)}
    field, box = parse_measure(measure, x0[measure.split(":")[0]].shape if measure.split(":")[0] in x0 else ())
    if field not in x0:
        raise ValueError(f"{field!r} is not a prognostic field of the regional adjoint "
                         f"({', '.join(x0)})")
    w = np.zeros(x0[field].shape)
    w[box] = 1.0
    w /= float(w.sum())
    adj = session.Adjoint(state, cfg, regularisation=regularisation, checkpoints=checkpoints,
                          allow_unproven_arch=allow_unproven_arch, held_radiation=held_radiation,
                          precision=precision, **{h: "held" for h in held}, **stabilisers)
    grads = adj.gradient(int(steps), {field: w}, slots=slots)
    end = session.get_field(adj.state, field).get().astype(np.float64)
    meta = {"case": case, "steps": int(steps), "measure": measure, "J": float(np.sum(end * w)),
            "woof": woof.__version__, "cupy": cp.__version__,
            "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "checkpoint_slots": slots, "seconds": time.time() - t0,
            "regularisation": adj.regularisation.as_dict(), **adj.info}
    if inert:
        meta["inert_options"] = inert
    if held:
        text = "held switches: " + ", ".join(held) + " (docs/adjoint.md, 'Held switches')"
        # with large-eddy stabilisers on as well, adj.info["approximate"] names them; keep both
        meta["approximate"] = ({**adj.info["approximate"], "held_switches": text} if adj.info.get("approximate")
                               else text)
    return {"meta": meta, "gradients": {f: v.get() for f, v in grads.items()}, "start": x0}


def write(result: dict, path) -> None:
    np.savez(path, __meta__=json.dumps(result["meta"]),
             **{"g_" + f: v for f, v in result["gradients"].items()},
             **{"x_" + f: v for f, v in result["start"].items()})

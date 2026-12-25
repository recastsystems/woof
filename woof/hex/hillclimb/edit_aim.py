# SPDX-License-Identifier: Apache-2.0
"""The aim of ``woof hex hillclimb edit``: where an edit of a given size most changes a chosen measure.

The engine's own ``woof hex sensitivity`` door (the adjoint of a scalar forecast measure, a mean over a circle and
levels at the end of a window of model steps) is run on the base start; nothing here differentiates anything.  Its
gradient is then read against the edit its member would be given: for each candidate centre the edit is made on the
gradient's own start, with its mass rebuild and its balanced wind, and the first-order change of the measure is the
sum of dJ/dx times what it changed (temperature, vapour, density, edge momentum).  The candidate with the largest
change is proposed as an edit, with the sign its goal asks for, ready to run as a member.  The member's own run is the
answer, the prediction the pointer.

The gradient is taken on ``aim.mesh`` (a global row; default the base's), whose start is built by the global door
from the same source and cycle: a 60 km gfs_v17 gradient needs more than a 32 GB card (the door's own price), so a
120 km gradient is the way to aim a 60 km run on one.  The proposal is a place and a sign, which do not depend on
the mesh.  Experimental, off by default.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..ad import gfs_v17_verdict as V
from .edit_spec import EditRefusal, edit_with_defaults


def _sensitivity_argv(aim: Mapping[str, Any], mesh: str, init: Path, out: Path, suite: str) -> list[str]:
    m = aim["measure"]
    argv = ["sensitivity", "--suite", suite, "--mesh", mesh, "--init", str(init), "--metric", str(m["metric"]),
            "--circle", f"{float(m['lat'])},{float(m['lon'])},{float(m['radius_km'])}", "--out", str(out), "--no-map"]
    if m.get("levels") and m["metric"] != "ps":
        argv += ["--levels", str(m["levels"])]
    if m.get("steps"):
        argv += ["--steps", str(int(m["steps"]))]
    if suite == "gfs_v17":   # the one-direction check: is the derivative right, and how far does it hold
        argv += ["--check", "one"]
    return argv


def _read_gradient(path: Path, name: str, n_cells: int) -> np.ndarray:
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    with NETCDF, Dataset(path) as ds:
        if name not in ds.variables:
            held = Path(path).with_name("sensitivity.UNCHECKED.nc")
            other = ("give the edit \"balance\": \"none\", which changes the temperature alone"
                     if name in ("dJ_drho", "dJ_drho_u") else "aim a thermal edit, whose field it judged")
            raise EditRefusal(f"{path} has no {name} (fields: {', '.join(ds.variables)}), so this aim places no edit"
                              + (f": the gradient's check could not judge that field, which is kept in {held}; {other}"
                                 if held.is_file() else ""))
        values = np.asarray(ds[name][...], np.float64)
    values = np.squeeze(values)
    if values.shape[0] != n_cells and values.ndim == 2 and values.shape[1] == n_cells:
        values = values.T
    if values.shape[0] != n_cells:
        raise EditRefusal(f"{name} has shape {values.shape}; the start has {n_cells} {'edges' if name == 'dJ_drho_u' else 'cells'}")
    return values                    # (cells or edges, levels)


def needed_fields(edit: Mapping[str, Any]) -> tuple[str, ...]:
    """The gradient's fields an aim reads to score ``edit``: the temperature's always; the vapour's for a moisture edit;
    the density's and the edge momentum's where the member's column is rebuilt (every balance but ``none``)."""
    full = edit_with_defaults(edit)
    return ("dJ_dtheta_m", *(("dJ_dqv",) if full["kind"] == "moisture" else ()),
            *(("dJ_drho", "dJ_drho_u") if full.get("balance", "none") != "none" else ()))


def aim_window(spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """The aim's gradient window, from the spec and the card this machine has: ``steps`` (the measure's own; else the door's default, or as many as
    fit the longest window that gives every field the edit needs), ``hours``, the ``fields`` it cannot give this edit
    (``lacks``) and the door's reason (``why``).  None where the gradient's mesh is not a global row or the suite is not
    gfs_v17: the door then answers for itself."""
    from ..ad import gfs_v17_door as door
    from ..global_door import load_table
    from .investigate_plan import card_in_hand
    aim, base = spec["aim"], spec["base"]
    row = aim.get("mesh") or (base["mesh"] if isinstance(base["mesh"], str) else None)
    table = load_table()
    mesh = next((r["mesh"] for r in table["rows"] if r["id"] == row), None)
    if base["suite"] != "gfs_v17" or mesh is None:
        return None
    dt, cells = door.forecast_step(mesh, {})[0], int(table["meshes"][mesh]["cells"])
    # the whole card less what a process holds outside its pool, as a question's plan reads it: what is free while the set is
    # planned says nothing about the lease its gradient gets
    total = card_in_hand().get("total_mib")
    room = None if total is None else int(total) - 700

    metric = (aim.get("measure") or {}).get("metric")

    def at(steps: int) -> dict[str, Any]:
        rule = door.window_reverse("sensitivity", steps * dt / 3600.0, cells=cells, card_mib=room, metric=metric)
        gives = rule["fields"]
        lacks = [] if gives is None else [f for f in needed_fields(aim["edit"]) if f not in gives]
        return {"steps": steps, "hours": steps * dt / 3600.0, "lacks": lacks, "why": rule["why"], "dt_s": dt, "row": row}

    given = (aim.get("measure") or {}).get("steps")
    most = door.DEFAULT_STEPS["sensitivity"]
    if given:
        window = at(int(given))
        most = int(given) - 1
    else:
        window = at(most)
    if window["lacks"]:
        fits = next((n for n in range(most, 0, -1) if not at(n)["lacks"]), None)
        if fits and not given:
            return at(fits)
        window["fits"] = fits
    return window


def window_refusals(spec: Mapping[str, Any]) -> list[str]:
    """Why the aim's window cannot place its edit, said while planning.  THE BREAKAGE THIS PREVENTS (19 Dec 2026): a window
    longer than the door's exact one carries the temperature alone, so a balanced aim on it ran its gradient on the card
    and was refused afterwards for the fields it lacks."""
    window = aim_window(spec)
    if not window or not window["lacks"]:
        return []
    edit = edit_with_defaults(spec["aim"]["edit"])
    ways = ([f"measure.steps {window['fits']} or fewer"] if window.get("fits") else [])
    if edit["kind"] == "thermal" and "dJ_dtheta_m" not in window["lacks"]:
        ways.append("the edit's \"balance\": \"none\", which changes the temperature alone")
    return [f"aim: {window['steps']} steps on {window['row']} is a window of {window['hours']:g} h ({window['why']}), whose "
            f"gradient does not give {', '.join(window['lacks'])}, which this {edit['kind']} edit needs"
            + (f": give {' or '.join(ways)}" if ways else "")]


def prediction_hour(window: Mapping[str, Any], every: float) -> dict[str, Any]:
    """The hour the aim's prediction is for, and whether the set's runs keep a history frame there.  THE BREAKAGE THIS PREVENTS
    (20 Dec 2026): the prediction was for 48 min and the first frame came at 6 h, so the answer of the member's own run could
    not be read beside it, and nothing said so."""
    hours = float(window["hours"])
    kept = abs(hours / every - round(hours / every)) < 1e-6
    out: dict[str, Any] = {"predicted_for_hour": round(hours, 4), "history_frame_then": kept}
    if not kept:
        out["prediction_words"] = (f"the prediction is for {hours:.2g} h after the start, and history every {every:g} h keeps no "
                                   "frame then: the member's maps and numbers are for later hours")
    return out


class _Gradient:
    """The sensitivity file's fields, read as an edit needs them, and the first-order change they give an edit."""

    def __init__(self, path: Path, state, leave_out=()):
        self.path, self.state, self.fields = path, state, {}
        self.left = np.zeros(state.geom.n_cells, bool)
        self.left[np.asarray(list(leave_out), int)] = True
        self.slot = np.full(state.geom.n_cells, -1, np.int64)

    def field(self, name: str) -> np.ndarray:
        if name not in self.fields:
            rows = self.state.u.shape[0] if name == "dJ_drho_u" else self.state.geom.n_cells
            self.fields[name] = _read_gradient(self.path, name, rows)
        return self.fields[name]

    def change(self, edit: Mapping[str, Any]) -> dict[str, float]:
        """dJ of ``edit`` as its member is given it, by the part of the state it changes.

        The gradient's variables are theta_m with the density held, the vapour, the model's density (rho / zz) with
        rho theta_m held, and the edge momentum.  With rho moved too, theta_m's own term carries theta_m d(rho) / rho."""
        from .edit_apply import RD, RV, edit_change
        state, geom = self.state, self.state.geom
        was = edit_change(state, edit)
        cells = was["cells"]
        out = {"temperature": 0.0}
        if cells.size == 0:
            return out
        keep = (~self.left[cells]).astype(float)[:, None]
        zz = state.zz[cells]
        (th0, th1), (qv0, qv1) = was["theta"], was["qv"]
        rho0, rho1 = (r / zz for r in was["rho"])
        thm0, thm1 = th0 * (1.0 + RV / RD * qv0), th1 * (1.0 + RV / RD * qv1)
        g = self.field("dJ_dtheta_m")[cells] * keep
        out["temperature"] = float(np.sum(g * (thm1 - thm0)))
        if np.any(qv1 != qv0):
            out["vapour"] = float(np.sum(self.field("dJ_dqv")[cells] * keep * (qv1 - qv0)))
        if np.any(rho1 != rho0):
            out["density"] = float(np.sum((g * thm0 / rho0 + self.field("dJ_drho")[cells] * keep) * (rho1 - rho0)))
        edges = np.union1d(was["edges"], geom.edges_of(cells)) if "density" in out else was["edges"]
        pair = geom.cells_on_edge[edges]
        edges, pair = edges[(pair >= 0).all(axis=1)], pair[(pair >= 0).all(axis=1)]
        if edges.size:
            u0 = state.original["u"][edges]
            u1 = u0.copy()
            u1[np.searchsorted(edges, was["edges"])] = was["u"][1]
            before = state.original["rho"][pair] / state.zz[pair]                    # (edges, 2, levels)
            after = before.copy()
            self.slot[cells] = np.arange(cells.size)
            at = self.slot[pair]
            after[at >= 0] = rho1[at[at >= 0]]
            self.slot[cells] = -1
            out["wind"] = float(np.sum(self.field("dJ_drho_u")[edges] * (0.5 * after.sum(1) * u1 - 0.5 * before.sum(1) * u0)))
        return out


def propose(aim: Mapping[str, Any], gradient_file: Path, start: Path, leave_out=()) -> dict[str, Any]:
    """The proposed edit from a sensitivity file on ``start``'s mesh. ``leave_out``: the few columns where the model does
    not follow the gradient to the size of an edit; they count for nothing in where it goes.

    Each place is scored by the edit its member is given: the temperature, the vapour, the density of the rebuilt column
    and the balanced wind.  THE BREAKAGE THIS PREVENTS (60 km gfs_v17, GFS 16 Dec 2026 12Z): scored by its temperature
    alone, a balanced 1 K edit was to lower the surface pressure by 118 Pa in 36 minutes; its wind turns the same
    gradient's answer to a rise of 82 Pa, and the member's pressure rose."""
    from scipy.spatial import cKDTree
    from .edit_apply import StartState
    from .edit_geometry import KM
    edit = edit_with_defaults(aim["edit"])
    state = StartState(start)
    geom = state.geom
    circle = (edit.get("region") or {}).get("circle")
    if circle is None:
        raise EditRefusal("aim.edit needs a circle region: the aim moves its centre")
    search = aim.get("search") or {"circle": {"lat": float(aim["measure"]["lat"]), "lon": float(aim["measure"]["lon"]),
                                              "radius_km": 3000.0, "taper_km": 0.0}}
    candidates = np.flatnonzero(geom.region_weight(search) > 0)
    if candidates.size == 0:
        raise EditRefusal("aim.search holds no cell of the gradient's mesh")
    gradient = _Gradient(gradient_file, state, leave_out)
    lat, lon = (np.round(x, 3) for x in geom.lat_lon_deg(geom.cell_xyz[candidates]))

    def at(i, source):
        return {**source, "region": {"circle": {**(source["region"]["circle"]), "lat": float(lat[i]), "lon": float(lon[i])}}}

    # A place's score changes over the edit's own width, so the places half a radius apart are scored first and then every
    # place near the best five of them: a search of thousands of cells costs some hundred trial edits.
    gap = 0.5 * float(circle["radius_km"]) * KM
    xyz = geom.cell_xyz[candidates]
    near = cKDTree(xyz).query_ball_point(xyz, 2.0 * np.sin(0.5 * gap / geom.radius))
    covered, first = np.zeros(candidates.size, bool), []
    for i, around in enumerate(near):
        if not covered[i]:
            first.append(i)
            covered[around] = True
    predicted = np.full(candidates.size, np.nan)

    def score(places):
        for i in places:
            if np.isnan(predicted[i]):
                predicted[i] = sum(gradient.change(at(i, edit)).values())

    score(first)
    score(sorted({j for i in sorted(first, key=lambda i: -abs(predicted[i]))[:5] for j in near[i]}))
    predicted = np.nan_to_num(predicted)
    goal = aim.get("goal", "largest")
    best = int(np.argmax(np.abs(predicted)))
    sign = -1.0 if goal != "largest" and (predicted[best] >= 0) != (goal == "increase") else 1.0
    proposed = at(best, json.loads(json.dumps(aim["edit"])))
    amount = {"thermal": "delta_t_k", "moisture": next((k for k in ("delta_g_per_kg", "delta_rh") if k in edit),
                                                       None)}.get(edit["kind"])
    if sign < 0:
        if amount is None:
            raise EditRefusal("the aim's goal needs the opposite sign of a scale moisture edit; give delta_rh or "
                              "delta_g_per_kg to aim a moisture edit at an increase or a decrease")
        proposed[amount] = -float(edit[amount])
    parts = gradient.change(edit_with_defaults(proposed))
    top = [{"lat": float(lat[i]), "lon": float(lon[i]), "predicted_change": float(predicted[i])}
           for i in np.argsort(-np.abs(predicted))[:5]]
    return {"proposed_edit": proposed, "predicted_change": float(sum(parts.values())), "predicted_parts": parts,
            "goal": goal, "candidates": int(candidates.size), "places_scored": int(np.count_nonzero(predicted)), "top": top, "columns_left_out": len(leave_out),
            "prediction": "first order: the gradient times everything the edit changes in the start (temperature, vapour, "
                          "the rebuilt column's density and the balanced wind); the member's run is the answer"}


def _checked_gradient(folder: Path, result: Mapping[str, Any], check: Mapping[str, Any] | None) -> Path:
    """The gradient this sensitivity job wrote, where its own ``check`` (the receipt's; None for a suite whose receipt has
    none) lets it place an edit (gfs_v17_verdict.places_edits): its derivative is right, and the model answers an edit's
    size by enough of what it predicts.  The job's exit code decides which file is this job's, not the files it left.
    THE BREAKAGE THIS PREVENTS: a set run again into its folder, whose job then stopped, read the earlier run's
    gradient, and the edit went where that one pointed."""
    code = result["returncode"]
    names = {V.exit_code(v): f"sensitivity.{mark}.nc" for v, mark in V.MARK.items()}
    gradient = folder / ({0: "sensitivity.nc", **names}.get(code, "sensitivity.nc"))
    if code in (0, *names) and gradient.is_file():
        if check is not None:
            allowed, why = V.places_edits(check)
        else:
            allowed, why = code == 0, "the gradient's own check withheld it"
        if allowed:
            return gradient
        raise EditRefusal(f"{why}, so it places no edit (kept as {gradient}; the check's reading is in {result['log']})")
    tail = Path(result["log"]).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
    raise EditRefusal((f"the sensitivity door stopped (exit {code})" if code else "the sensitivity door wrote no gradient")
                      + ": " + " | ".join(tail))


def run_aim(run, aim: Mapping[str, Any]) -> dict[str, Any]:
    """Build the gradient mesh's start, run the sensitivity door on it (a card job, under the run's forecast
    prefix), and propose the edit."""
    from .edit import Forecast, _global_argv, _logged
    out = run.out / "aim"
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    base = dict(run.spec["base"])
    mesh_row = aim.get("mesh") or (base["mesh"] if isinstance(base["mesh"], str) else None)
    if mesh_row is None:
        raise EditRefusal("aim on a mesh-plan base needs aim.mesh, a global row to take the gradient on")
    record: dict[str, Any] = {"mesh": mesh_row}
    if mesh_row == base["mesh"]:
        init, forecast, rows = Path(run.base["init"]), run.base["forecast_argv"], run.base.get("mesh_rows")
    else:
        work = out / "base"
        argv = [*_global_argv({**base, "mesh": mesh_row, "hours": 1, "history_every_hours": 1}, work),
                "--skip", "forecast", "--skip", "products", "--skip", "export", "--skip", "score"]
        rc = _logged([sys.executable, "-m", "woof.hex.cli", *argv], run.out / "logs" / "aim-base.log", dict(os.environ))
        if rc:
            raise EditRefusal(f"the aim's start on {mesh_row} exited {rc}; log logs/aim-base.log")
        plan = json.loads((work / "global-plan.json").read_text(encoding="utf-8"))
        init, rows = Path(plan["paths"]["init"]), plan["paths"]["mesh_rows"]
        forecast = plan["commands"]["forecast"]
    # The sensitivity door is given the start's own grid file: the global door keeps it as <cache>/meshes/x1.N/,
    # which the door's mesh search (a name hex-x1.N-native) does not reach.  THE BREAKAGE THIS PREVENTS (96 GB box,
    # 18 Dec 2026): "--mesh hex-x1.40962-native: no grid file found ... Nothing ran".
    mesh_name = (forecast[forecast.index("--grid") + 1] if "--grid" in forecast
                 else forecast[forecast.index("--mesh") + 1])
    env = {**os.environ, "WOOF_HEX_MESH_ROWS": os.pathsep.join(filter(None, [rows, os.environ.get(
        "WOOF_HEX_MESH_ROWS")]))}
    if (out / "sensitivity").exists():
        # an earlier run's output goes before the door runs again (its log stays in logs/): the door refuses a folder
        # that already holds its physics start, so the set could not be aimed again
        shutil.rmtree(out / "sensitivity")
    window = aim_window({**run.spec, "aim": aim})
    if window:
        aim = {**aim, "measure": {**aim["measure"], "steps": window["steps"]}}
        record.update(prediction_hour(window, float(base["history_every_hours"])))
    argv = _sensitivity_argv(aim, mesh_name, init, out / "sensitivity", base["suite"])
    record["sensitivity_argv"] = argv
    # A card job of its own: under the forecast prefix, or under the one-lease command when the set runs that way
    # (the forecasts' single lease starts after the aim has chosen its member).
    result = Forecast("aim", argv, env, run.out / "logs" / "aim-sensitivity.log", run.prefix or run.one_lease).run()
    record["sensitivity"] = result
    receipt, doc = out / "sensitivity" / "receipt.json", {}
    if receipt.is_file():
        try:
            doc = json.loads(receipt.read_text(encoding="utf-8"))
        except ValueError:
            pass
    check = (doc.get("check") or {}) if base["suite"] == "gfs_v17" else None
    gradient = _checked_gradient(out / "sensitivity", result, check)
    record["sensitivity_verdict"] = (check or {}).get("verdict") or doc.get("verdict") or doc.get("status")
    far = (check or {}).get("reach") or {}
    record["sensitivity_reach"] = far.get("words")
    record.update(propose(aim, gradient, init, ((far.get("where") or {}).get("columns") or ())))
    record["seconds"] = round(time.monotonic() - started, 1)
    (out / "aim.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return record


__all__ = ["aim_window", "needed_fields", "prediction_hour", "run_aim", "propose", "window_refusals"]

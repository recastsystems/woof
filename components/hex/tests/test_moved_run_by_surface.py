"""A region that moves forecasts what the same region standing still does, on every kind of surface.

THE BREAKAGE THIS PREVENTS (to 0.7.14): the first output after a move had 2 m air about half a degree too warm over
snow-covered land. The move took the air at its height above the sea, so over uneven ground the cold air at the ground
was replaced by air from above it, and no test compared a moved forecast with one that had not moved.

A card test on prepared starts. WOOF_HEX_MOVED_RUN_CASES names one folder a suite, each with ``case.json``, ``c/`` (the
start, ``woof hex moving stage`` and ``moving prepare``) and ``m/`` (one region a little further on, ``moving
prepare-member``). The bounds are for this one: GFS 15 Jan 2026 00Z, 15 km within
350 km of 48 N 66 W (transition 270 km) in a 160 km globe, 55 levels, 75 s, the member at 48.75 N 64 W; one folder with
``--physics-suite=rrfs_v2_dev``, one with ``--physics-suite=convection_permitting``. About three minutes of card time each."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

CASES = [part for part in os.environ.get("WOOF_HEX_MOVED_RUN_CASES", "").split(os.pathsep) if part]
#: Largest mean difference and mean distance, moved minus unmoved, half an hour after the move: 2 m temperature (K),
#: skin temperature (K), snow water (mm), top soil temperature (K), sensible heat (W m-2). A fifth to a third above what
#: `rrfs_v2_dev` and the default suite gave on 22 Dec 2026 (15 km region in a 160 km globe, GFS 15 Jan 2026 00Z). To
#: 0.7.14 the same cases gave +0.21 and +0.24 K at 2 m over snow; with the skin of one old cell its distance was 0.38 K.
#: Part ice is wide: the RRFS suites carry the ice as an amount, so a new cell with less of it than its old ones is warmer.
BOUNDS = {
    "land with snow": dict(t2m=(.10, .30), skintemp=(.10, .35), snow=(.3, 7.), tslb=(.10, .70), hfx=(1., 3.5)),
    "land without snow": dict(t2m=(.10, .45), skintemp=(.10, .60), snow=(.01, .05), tslb=(.10, .65), hfx=(1.2, 6.5)),
    "part ice": dict(t2m=(.40, .70), skintemp=(.95, 2.), snow=(3.6, 5.), tslb=(.10, .75), hfx=(5., 11.)),
    "water": dict(t2m=(.03, .10), skintemp=(.02, .18), snow=(.07, .07), tslb=(.02, .18), hfx=(.4, 2.)),
}


def by_surface(overlap, land, unmoved, moved, names=("t2m", "skintemp", "snow", "tslb", "hfx")):
    """{surface: {name: (mean difference, mean distance)}} on the new mesh, over old cells of the same surface.

    ``overlap``: old cells' area in each new cell; ``land``: (old, new) land flags; the rest are the two outputs' words."""
    kind = [np.where(flag, np.where(out["snow"] > 3., 0, 1), np.where(out["xice"] >= .02, 2, 3))
            for flag, out in zip(land, (unmoved, moved))]
    whole, found = np.asarray(overlap.sum(axis=1)).ravel(), {}
    for index, surface in enumerate(BOUNDS):
        part = overlap[:, kind[0] == index]
        share = np.asarray(part.sum(axis=1)).ravel()
        here = (kind[1] == index) & (share > .02*whole)
        if here.any():
            found[surface] = {"cells": int(here.sum())}
            for name in names:
                gap = moved[name][here] - (part @ unmoved[name][kind[0] == index])[here]/share[here]
                found[surface][name] = float(gap.mean()), float(np.abs(gap).mean())
    return found


def test_the_measure_compares_like_with_like():
    from scipy.sparse import csr_matrix
    overlap = csr_matrix(np.array([[1., 1., 0.], [0., 1., 3.]]))
    old = dict(snow=np.array([50., 0., 0.]), xice=np.zeros(3), t2m=np.array([260., 280., 290.]))
    new = dict(snow=np.array([50., 0.]), xice=np.zeros(2), t2m=np.array([261., 290.]))
    found = by_surface(overlap, (np.array([True, True, False]), np.array([True, False])), old, new, ("t2m",))
    assert found == {"land with snow": {"cells": 1, "t2m": (1., 1.)}, "water": {"cells": 1, "t2m": (0., 0.)}}


def _segment(case, folder, out, member, hours, before=None, operator=None):
    """One segment as the controller launches it (moving_run.Controller.launch)."""
    from woof.hex.moving_run import RUN_STATE_VARIABLES, segment_command
    (out / "control").mkdir(parents=True)
    place = folder / ("c" if member == "start" else "m")
    files = {name: str(place / f"{member}{end}") for name, end in
             dict(grid=".grid.nc", static=".static.nc", init=".init.nc", mesh_rows="-rows.json").items()}
    # A plain run: without the settings of the tests (strict arithmetic, caches off), with the programs that were named.
    env = {k: v for k, v in os.environ.items() if k not in RUN_STATE_VARIABLES and k != "GPUWM_NUMERICS"
           and (k.startswith("GPUWM_HEX_RW_") or not k.startswith(("WOOF_FWD", "WOOF_HEX_")))}
    env.update(GPUWM_WRF_EXACT="0", WOOF_HEX_MESH_ROWS=files["mesh_rows"], WOOF_HEX_MOVING_HEIGHT_REMAP="absolute",
               WOOF_HEX_MOVING_CHECKPOINT_OUT=str(out / "boundary.pkl"), WOOF_HEX_MOVING_CONTROL=str(out / "control"),
               WOOF_HEX_MOVING_SEAL_EVERY_SECONDS="0")
    if before:
        env["WOOF_HEX_MOVING_CHECKPOINT_IN"] = str(before / "boundary.pkl")
    if operator:
        env.update(WOOF_HEX_MOVING_OPERATOR=str(operator), WOOF_HEX_MOVING_SOURCE_GRID=str(folder / "c/start.grid.nc"))
    command = segment_command(case, dict(mesh=member, dt_seconds=case["dt_seconds"], **files), out, hours, 30.,
                              init_source="prepared start")
    with open(out / "forecast.log", "w") as log:
        code = subprocess.run([str(word) for word in command], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    assert code == 0, (out / "forecast.log").read_text()[-1500:]
    return files


def _words(out, at):
    import netCDF4
    path, = (out / "fc").glob(f"**/*history.*_{at}.nc")
    with netCDF4.Dataset(path) as data:
        words = {name: np.asarray(data[name][0], float) for name in ("t2m", "skintemp", "snow", "xice", "hfx", "tslb")}
    words["tslb"] = words["tslb"][:, 0]
    return words


@pytest.mark.gpu
@pytest.mark.skipif(not CASES, reason="WOOF_HEX_MOVED_RUN_CASES names no prepared start")
@pytest.mark.parametrize("folder", CASES, ids=[Path(part).name for part in CASES])
def test_a_moved_run_stays_beside_the_unmoved_one(folder, tmp_path):
    import netCDF4
    from scipy.sparse import csr_matrix
    from woof.hex.cli import main
    folder = Path(folder)
    case = json.loads((folder / "case.json").read_text())
    member = sorted((folder / "m").glob("mn*.init.nc"))[0].name.split(".")[0]
    _segment(case, folder, tmp_path / "start", "start", 1.)
    old = _segment(case, folder, tmp_path / "unmoved", "start", .5, tmp_path / "start")
    operator = tmp_path / "operator.npz"
    assert not main(["moving", "operator", old["grid"], str(folder / f"m/{member}.grid.nc"), str(operator)])
    new = _segment(case, folder, tmp_path / "moved", member, .5, tmp_path / "start", operator)
    land = []
    for files in (old, new):
        with netCDF4.Dataset(files["init"]) as data:
            land.append(np.asarray(data["landmask"][:]) > .5)
    with np.load(operator, allow_pickle=False) as kept:
        overlap = csr_matrix((kept["data"], kept["indices"], kept["indptr"]), shape=tuple(kept["shape"]))
    found = by_surface(overlap, land, _words(tmp_path / "unmoved", "01.30.00"), _words(tmp_path / "moved", "01.30.00"))
    print(json.dumps(found, indent=1))
    assert set(found) == set(BOUNDS), "the case holds no cell of one kind of surface"
    beyond = [f"{surface} {name}: mean {row[name][0]:+.3f}, distance {row[name][1]:.3f} against {bound}"
              for surface, row in found.items() for name, bound in BOUNDS[surface].items()
              if abs(row[name][0]) > bound[0] or row[name][1] > bound[1]]
    assert not beyond, "\n".join(beyond)

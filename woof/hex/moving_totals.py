"""Rain and snow totals, and storm tracks, on a map that stands still while the run's mesh moves under it.

Every total a frame carries counts from the start of the run. At a move it goes to the new mesh as area means, which
keeps the water of the run and not the water of a place: a map cell reads other cells before and after, of other sizes.
The rain of a window that holds a move (the last hour, 6 h, a day) and the snowfall of the run are differences of such
totals, so they took that change of cells for rain, or for a total that fell.

The joined total of a map cell is what fell on it: the total of the first mesh, and after each move the increase on the
mesh the run then had. At a move both meshes have a frame of the same time, so the step between them is known.

The largest value of an output interval (updraft helicity, the strongest wind, hail) starts again from zero on the new
mesh. Only the older mesh's frame of the move holds the interval that ended there, so the two frames are folded.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

#: The totals a converted frame carries from the start of the forecast.
RUN_TOTALS = ("RAINNC", "RAINC", "RAINSH", "SNOWNC", "GRAUPELNC", "HAILNC", "SNOWFALLAC", "ACSNOW", "ACGRAUP", "ACFRAIN",
              "MPAS_RAINNC", "MPAS_RAINC", "MPAS_SNOWNC", "MPAS_GRAUPELNC")
#: The largest and the smallest value since an earlier frame, which start again at a move. REFC and REFD_MAX are not
#: here: a converted frame's are the reflectivity of the moment.
INTERVAL_MAXIMA = ("UP_HELI_MAX", "UP_HELI_MAX01", "UP_HELI_MAX02", "UP_HELI_MAX03", "MPAS_UPDRAFT_HELICITY_MAX_16",
                   "WSPD10MAX", "MPAS_WIND_SPEED_10M_MAX", "MPAS_WIND_SPEED_LEVEL1_MAX", "MPAS_WIND02_MAX",
                   "MPAS_W_VELOCITY_MAX", "HAILCAST_DIAM_MAX", "HAIL_MAXK1", "HAIL_MAX2D", "MPAS_HAILCAST_DIAM_MAX",
                   "MPAS_HAIL_MAXK1", "MPAS_HAIL_MAX2D", "MPAS_GRAUPEL_MAX", "MPAS_PRATE_MAX", "MPAS_LTG3_MAX",
                   "MPAS_REFL10CM_1KM_MAX", "MPAS_REFL10CM_COMPREF_MAX")
INTERVAL_MINIMA = ("UP_HELI_MIN", "UP_HELI_MIN01", "UP_HELI_MIN02", "UP_HELI_MIN03", "MPAS_UPDRAFT_HELICITY_MIN",
                   "MPAS_UPDRAFT_HELICITY_MIN_01", "MPAS_UPDRAFT_HELICITY_MIN_02", "MPAS_UPDRAFT_HELICITY_MIN_03",
                   "MPAS_UPDRAFT_HELICITY_MIN_16", "MPAS_W_VELOCITY_MIN")


class StillTotals:
    """Each member's rain and snow so far at the points of a window that stands still. They never fall.

    :meth:`move` gives a move's frame on both meshes; every later total is then the older mesh's plus what fell since.
    A move with no frame of the older mesh left to read is not joined: a point then keeps the largest total it has had.

    THE BREAKAGE THIS PREVENTS (0.7.15): the first storm ensemble with rain in it stopped its maps at the first move
    ("member cumulative precipitation reset; QPF would be invalid", 0.40 mm then 0.12 mm at one point). Holding the
    largest total alone kept the maps going and missed the rain of a point until its lower total had caught up.

    THE BREAKAGE THE FOLD PREVENTS (0.7.15, any moving run): moves fall on output times, and the window kept the new
    mesh's frame, whose maxima are zero. The updraft helicity track of the hour before each move was blank, and that
    hour was missing from the 3 h and whole-run tracks and from the strongest wind of the run."""

    def __init__(self):
        self._ended: dict[tuple[str, str], Any] = {}
        self._held: dict[tuple[str, str], Any] = {}
        self._step: dict[tuple[str, str], Any] = {}
        self.points = 0
        self.largest_mm = 0.0
        self.moves = 0

    def move(self, key: str, older: Mapping[str, Any], newer: Mapping[str, Any], *, same_time: bool = True) -> None:
        """Member ``key`` moved: its frame at that time on the mesh it left and on the one it went to.

        ``same_time``: the next frame held is the move's own. A later one takes the ended interval too, unless it is
        the first frame of the window, whose own interval may have begun after the move."""
        import numpy as np
        if same_time or any(held[0] == key for held in self._held):
            for names, fold in ((INTERVAL_MAXIMA, np.fmax), (INTERVAL_MINIMA, np.fmin)):
                for name in names:
                    if older.get(name) is not None:
                        before = self._ended.get((key, name))
                        self._ended[key, name] = older[name] if before is None else fold(before, older[name])
        for name in RUN_TOTALS:
            if older.get(name) is None or newer.get(name) is None or older[name].shape != newer[name].shape:
                continue
            step = np.asarray(older[name], np.float64) - np.asarray(newer[name], np.float64)
            # off either mesh the two have nothing to join
            step = np.where(np.isfinite(step), step, 0.0)
            before = self._step.get((key, name))
            self._step[key, name] = step if before is None else before + step
        self.moves += 1

    def hold(self, key: str, fields: dict[str, Any]) -> None:
        """Join ``fields``' totals of member ``key`` to the ones its earlier frames had; frames come in time order."""
        import numpy as np
        for names, fold in ((INTERVAL_MAXIMA, np.fmax), (INTERVAL_MINIMA, np.fmin)):
            for name in names:
                ended, now = self._ended.pop((key, name), None), fields.get(name)
                if ended is not None and now is not None and ended.shape == now.shape:
                    fields[name] = fold(ended, now).astype(now.dtype)      # off one mesh (NaN): the other's
        for name in RUN_TOTALS:
            now = fields.get(name)
            if now is None:
                continue
            step = self._step.get((key, name))
            if step is not None and step.shape == now.shape:
                now = fields[name] = np.maximum(np.asarray(now, np.float64) + step, 0.0).astype(now.dtype)
            before = self._held.get((key, name))
            if before is not None and before.shape == now.shape:
                low = now < before      # False where either is off the mesh (NaN)
                if low.any():
                    self.points += int(low.sum())
                    self.largest_mm = max(self.largest_mm, float((before - now)[low].max()))
                    now = fields[name] = np.where(low, before, now)
            self._held[key, name] = now

    def receipt(self) -> dict[str, Any]:
        return dict(points_kept=self.points, largest_fall_mm=self.largest_mm, moves_joined=self.moves)


def _totals(path: Path) -> dict[str, Any]:
    """The totals and interval values of a converted frame.

    THE BREAKAGE THE LOCK PREVENTS (hrrrv5 at 3 km over four moves, 22 Dec 2026): each view joins its frames on its own
    thread. Two of them opened files at once, HDF5 answered "Can't open HDF5 attribute", and the maps of the whole
    segment ended there."""
    import netCDF4
    import numpy as np

    from .netcdf_lock import NETCDF
    with NETCDF, netCDF4.Dataset(str(path)) as data:
        data.set_auto_mask(False)
        out = {}
        for name in RUN_TOTALS + INTERVAL_MAXIMA + INTERVAL_MINIMA:
            if name in data.variables:
                variable = data.variables[name]
                value = np.asarray(variable[:])
                missing = getattr(variable, "_FillValue", None)
                out[name] = np.where(value == missing, np.nan, value).astype(value.dtype) if missing is not None else value
        return out


def join_frames(frames: Sequence[tuple[str, Path]], older: Mapping[str, Path], scratch: Path,
                own: Sequence[Path] = ()) -> list[Path]:
    """The converted ``frames`` ``[(stamp, path)]`` of one run, in time order on one map grid, with joined totals
    and the intervals that ended at a move.

    ``older`` is ``{stamp: the converted frame of the mesh the run left at that time}``. A frame whose totals change is
    written again in ``scratch``: the converted ones may be links into the run's frame cache. The ones named in ``own``
    were converted for this call alone and take the joined planes where they are.

    THE COST THAT REMOVES (0.7.15, a moving region of 38,802 cells): 20 to 45 GB of scratch a segment, a third of it
    second copies of whole frames in which a few planes differed."""
    import shutil

    import netCDF4
    import numpy as np

    from .netcdf_lock import NETCDF

    totals = StillTotals()
    own = {Path(p) for p in own}
    waiting = sorted(older)
    out = []
    for stamp, path in frames:
        carried = _totals(path)
        while waiting and waiting[0] <= stamp:
            when = waiting.pop(0)
            if when == stamp:
                totals.move("", _totals(older[when]), carried)
        joined = dict(carried)
        totals.hold("", joined)
        changed = [n for n in joined if not np.array_equal(joined[n], carried[n], equal_nan=True)]
        if changed:
            copy = Path(path)
            if copy not in own:
                copy = scratch / f"{len(out):04d}" / Path(path).name
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, copy)
            with NETCDF, netCDF4.Dataset(str(copy), "r+") as data:
                data.set_auto_mask(False)
                for name in changed:
                    missing = getattr(data.variables[name], "_FillValue", None)
                    data.variables[name][:] = (joined[name] if missing is None else
                                               np.where(np.isnan(joined[name]), missing, joined[name]))
            path = copy
        out.append(Path(path))
    return out

"""The ensemble's soundings: the members' mean, and every member with the 10th to 90th percentile envelope.

THE BREAKAGE THIS PREVENTS: a hex ensemble left one sounding per member in each member's own folder, with no mean, no
spread and no view of all the members; the same ask of WOOF-ArWen's ensemble draws both every hour (``woof soundings``).
This hands WOOF-ArWen's own renderer (:func:`woof.soundings.render_run`) the members' converted frames in the layout it
reads, ``members/<member>/<domain>/wrfout*``, for the points the members' own maps use.

The pictures and their profile JSON go in ``ensemble-products/soundings``, listed by ``soundings-manifest.json``.
A failure is named in the ensemble receipt and on the stage's last line; it never costs the maps.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
from pathlib import Path
import shutil
import time

#: The two pictures drawn at every point and hour.
MODES = ("mean", "all")
MANIFEST = "soundings-manifest.json"
FOLDER = "soundings"


def _window_points(window: str) -> list[tuple[str, float, float]] | None:
    """The cities inside a view's window (``region:LAT,LON,WIDTH_KM,HEIGHT_KM``: a zoom globe's fine region), nearest
    its centre first, else its centre; None for a window that is the whole mesh."""
    from . import products_door as door

    kind, _, text = str(window).partition(":")
    try:
        lat, lon, width, height = (float(part) for part in text.split(",")[:4])
    except ValueError:
        return None
    if kind != "region":
        return None

    def inside(point) -> bool:
        east = ((point[2] - lon + 180.0) % 360.0 - 180.0) * 111.2 * math.cos(math.radians(lat))
        return abs(east) <= 0.45 * width and abs(point[1] - lat) * 111.2 <= 0.45 * height

    found = sorted((point for point in door.REGION_CITIES if inside(point)),
                   key=lambda point: door.great_circle_km(lat, lon, point[1], point[2]))
    from .point_products import centre_first
    return centre_first(found, "Region centre", round(lat, 3), round(lon, 3))[:door.DEFAULT_REGION_POINT_COUNT]


def points_for(mesh: Path, asked: str | None = None, window: str = "mesh",
               requested: tuple[float, float] | None = None) -> list[tuple[str, float, float]]:
    """``(name, latitude, longitude)`` of the ensemble's soundings: those asked for (``--points``), else what the
    members' own point pictures take: the place the run was asked for (``requested``, else the middle of the area),
    then the cities on a limited-area mesh or in a zoom globe's fine region; the world set on a globe. A point off the
    mesh is left out."""
    from . import products_door as door
    from .point_products import REQUESTED_POINT, centre_first

    if asked:
        points = door.parse_point_text(asked)
        check = door.mesh_point_check(mesh, points)
        return points if check is None else list(check[0])
    in_window = _window_points(window)
    if in_window is not None:
        return in_window if requested is None else centre_first(
            [point for point in in_window if point[0] != "Region centre"], REQUESTED_POINT, *requested)
    check = door.mesh_point_check(mesh, door.REGION_CITIES)
    if check is None:
        return []
    if check[1]:                                    # some city of the world is off this mesh: a region
        return door.region_default_points(check, requested)
    return list(door.GLOBAL_POINTS)


def points_with_data(frame: Path, points) -> tuple[list, list[str]]:
    """The points whose place on the members' frames has a surface, and the names of the others; when none has, the
    middle of the area.

    THE BREAKAGE THIS PREVENTS (a 60 km radius region at 47.5N 123.5W, 15 Dec 2026): Seattle lies on the mesh's coarse rim,
    which the frames leave blank, and one blank point ends the renderer for every point."""
    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(frame) as data:
        lat, lon, surface = (np.ma.filled(np.ma.asarray(data.variables[name][0], np.float64), np.nan)
                             for name in ("XLAT", "XLONG", "PSFC"))
    rows, columns = surface.shape

    def nearest(at_lat: float, at_lon: float) -> tuple[int, int, float]:
        north = lat - at_lat
        east = ((lon - at_lon + 180.0) % 360.0 - 180.0) * math.cos(math.radians(at_lat))
        away = np.where(np.isfinite(north + east), north**2 + east**2, np.inf)
        row, column = np.unravel_index(int(np.argmin(away)), away.shape)
        return int(row), int(column), math.sqrt(float(away[row, column]))

    def covered(point) -> bool:
        row, column, away = nearest(point[1], point[2])
        beside = surface[max(0, row - 1):row + 2, max(0, column - 1):column + 2]
        step = abs(lat[min(row + 1, rows - 1), column] - lat[max(row - 1, 0), column])
        return bool(np.isfinite(beside).all()) and away <= max(2.0 * float(step), 0.05)

    kept = [point for point in points if covered(point)]
    left = [point[0] for point in points if point not in kept]
    if not kept and points:
        middle = ("Region centre", round(float(lat[rows // 2, columns // 2]), 3),
                  round(float(lon[rows // 2, columns // 2]), 3))
        kept = [middle] if covered(middle) else []
    return kept, left


def on_the_hour(stamps) -> list[str]:
    """The valid times a sounding is drawn at: the whole hours, or every time when none falls on one."""
    stamps = sorted(stamps)
    return [stamp for stamp in stamps if stamp[14:19] == "00:00"] or stamps


def _place(frame: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(frame, target)
    except OSError:
        shutil.copy2(frame, target)


class Soundings:
    """Draws the points' pictures from each block of converted frames, and lists them all in one manifest."""

    def __init__(self, out: Path, points, *, brand: str, start: str, domain: str = "d01", threads: int = 4):
        self.out = Path(out) / FOLDER
        self.asked = [(str(name), float(lat), float(lon)) for name, lat, lon in points]
        self.points: list[dict] | None = None       # named from the first block's frames
        self.left_out: list[str] = []
        self.settings = {"brand": brand, "init": _dt.datetime.strptime(start[:19], "%Y-%m-%d_%H:%M:%S").strftime(
            "%Y-%m-%dT%H:%MZ")}
        self.domain, self.threads = domain, max(1, int(threads))
        self.pictures: list[dict] = []
        self.document: dict = {}
        self.failed: list[str] = []
        self.seconds = 0.0

    def draw(self, converted: dict, scratch: Path) -> None:
        """``converted``: ``{member: {valid time: converted frame}}``, one block of hours; every member's frames are on
        disk when this is called and may be removed when it returns."""
        times = set(on_the_hour({stamp for frames in converted.values() for stamp in frames}))
        if not times or not self.asked or self.points == [] or self.failed:
            return
        from .netcdf_lock import engine_soundings
        render_run = engine_soundings().render_run

        from .column_store import engine_writer
        began = time.monotonic()
        root = Path(scratch) / FOLDER
        shutil.rmtree(root, ignore_errors=True)
        try:
            if self.points is None:
                first = next(iter(converted.values()))
                kept, self.left_out = points_with_data(Path(first[min(first)]), self.asked)
                self.points = [{"label": name, "lat": lat, "lon": lon} for name, lat, lon in kept]
                if not kept:
                    return
            for member, frames in converted.items():
                for stamp, frame in frames.items():
                    if stamp in times:
                        _place(Path(frame), root / "members" / member / self.domain
                               / f"wrfout_{self.domain}_{stamp.replace(':', '_')}")
            engine_writer()
            manifest = render_run(root, points=self.points, out=self.out, modes=MODES, domain=self.domain,
                                  interval_minutes=60, settings=self.settings, threads=self.threads)
            self.document = json.loads(Path(manifest).read_text(encoding="utf-8"))
            self.pictures += self.document.get("pictures") or []
        except Exception as error:  # noqa: BLE001 -- the maps stand; the receipt and the last line name it
            self.failed.append(f"{type(error).__name__}: {error}"[:300])
        finally:
            shutil.rmtree(root, ignore_errors=True)
            self.seconds += time.monotonic() - began

    def finish(self) -> dict:
        """The receipt block: the manifest over every block, the points and the pictures, or why there are none."""
        if self.pictures:
            (self.out / MANIFEST).write_text(json.dumps({**self.document, "pictures": self.pictures}, indent=2) + "\n",
                                             encoding="utf-8")
        return {"pictures": len(self.pictures), "points": [point["label"] for point in self.points or ()],
                **({"off_the_area": self.left_out} if self.left_out else {}),
                "modes": list(MODES), "seconds": round(self.seconds, 1),
                **({"manifest": f"{FOLDER}/{MANIFEST}"} if self.pictures else {}),
                **({"failed": self.failed[0]} if self.failed else {})}

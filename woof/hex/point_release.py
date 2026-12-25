# SPDX-License-Identifier: Apache-2.0
"""``--source-table FILE``: a point source released into the forecast as a passive tracer.

The table is plain text, one waypoint a line, commas or spaces between the columns, the first line naming them::

    # settling_m_s = 0.0
    # dry_deposition_m_s = 0.0
    time,                 lat,    lon,     height_m, rate_kg_s
    2025-05-16T18:00:00Z, 38.10,  -85.60,  50,       2.0
    2025-05-16T21:00:00Z, 38.10,  -85.60,  50,       0

``time`` is a UTC time, or a number of seconds since the forecast's start.  ``height_m`` is above the ground.
``rate_kg_s`` holds from its line to the next one's time; the source moves in a straight line between two lines
whose places differ, so the same table describes a chimney and an aircraft.  The last line ends the release.  The
optional ``#`` settings are ``name`` (the tracer's name in the output, ``plume``), ``settling_m_s``,
``dry_deposition_m_s`` and ``mass_extinction_m2_kg`` (0 each).

The mass goes into the model cell and level the source is in during each step, in the release's own amount: the
receipt's ledger closes on it.  From there it rides the dycore's monotonic scalar transport, the boundary layer's
mixing, settling and deposition of :class:`woof.hex.chem_transport.ChemistryTransport`.  The tracer is passive: it
changes no weather field, so a run with a table and one without have the same weather.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import re
from typing import Any

COLUMNS = ("time", "lat", "lon", "height_m", "rate_kg_s")
SETTINGS = {"name": "plume", "settling_m_s": 0.0, "dry_deposition_m_s": 0.0, "mass_extinction_m2_kg": 0.0}
#: The suite a run that names no physics takes with a source table: the storm physics of a 3 km forecast, which
#: carries the tracer.
DEFAULT_SUITE = "convection_permitting"
EARTH_M = 6371229.0


class PointReleaseError(ValueError):
    """The source table cannot be read, or releases nothing into this forecast."""


@dataclass(frozen=True)
class Waypoint:
    time: float | str       # seconds since the start, or the UTC text until the start is known
    lat: float
    lon: float
    height_m: float
    rate_kg_s: float
    line: int


@dataclass(frozen=True)
class SourceTable:
    path: Path
    sha256: str
    settings: dict[str, Any]
    rows: tuple[Waypoint, ...]

    @property
    def species(self):
        from .chem_transport import ChemistrySpecies
        s = self.settings
        return ChemistrySpecies(s["name"], s["dry_deposition_m_s"], s["settling_m_s"], s["mass_extinction_m2_kg"])


def read_table(path: str | Path) -> SourceTable:
    """The table at ``path``; a line that cannot be read is named by its number."""
    path = Path(path).expanduser()
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise PointReleaseError(f"--source-table {path}: {error}") from None
    settings, header, rows = dict(SETTINGS), None, []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            match = re.fullmatch(r"#\s*([a-z_0-9]+)\s*[=:]\s*(\S+)\s*", line)
            if match and match[1] in SETTINGS:
                try:
                    settings[match[1]] = match[2] if match[1] == "name" else float(match[2])
                except ValueError:
                    raise PointReleaseError(f"--source-table {path} line {number}: {match[1]} is a number, not "
                                            f"{match[2]!r}") from None
            continue
        words = [word for word in (line.split(",") if "," in line else line.split())]
        words = [word.strip() for word in words]
        if header is None:
            header = [word.lower() for word in words]
            if sorted(header) != sorted(COLUMNS):
                raise PointReleaseError(f"--source-table {path} line {number}: the first line names the columns "
                                        f"{', '.join(COLUMNS)}, not {', '.join(words)}")
            continue
        if len(words) != len(header):
            raise PointReleaseError(f"--source-table {path} line {number}: {len(words)} values for {len(header)} columns")
        row = dict(zip(header, words))
        values = {}
        for name in COLUMNS[1:]:
            try:
                values[name] = float(row[name])
            except ValueError:
                values[name] = math.nan
            if not math.isfinite(values[name]):
                raise PointReleaseError(f"--source-table {path} line {number}: {name} is a number, not {row[name]!r}")
        for name, low, high in (("lat", -90.0, 90.0), ("lon", -360.0, 360.0), ("height_m", 0.0, 80000.0),
                                ("rate_kg_s", 0.0, math.inf)):
            if not low <= values[name] <= high:
                raise PointReleaseError(f"--source-table {path} line {number}: {name} {values[name]:g} is not between "
                                        f"{low:g} and {high:g}")
        try:
            when: float | str = float(row["time"])
        except ValueError:
            when = row["time"]
            _instant(when, path, number)
        rows.append(Waypoint(when, values["lat"], values["lon"], values["height_m"], values["rate_kg_s"], number))
    if len(rows) < 2:
        raise PointReleaseError(f"--source-table {path} needs two lines or more: one that starts the release and one "
                                "that ends it")
    if not any(row.rate_kg_s > 0 for row in rows[:-1]):
        raise PointReleaseError(f"--source-table {path} releases nothing: every rate before the last line is 0")
    table = SourceTable(path.resolve(), hashlib.sha256(raw).hexdigest(), settings, tuple(rows))
    table.species     # the tracer's own checks of its name and coefficients
    return table


def _instant(text: str, path: Path, number: int) -> float:
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00").replace("_", "T"))
    except ValueError:
        raise PointReleaseError(f"--source-table {path} line {number}: time is a UTC time like 2025-05-16T18:00:00Z, "
                                f"or seconds since the start, not {text!r}") from None
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()


def seconds_since(table: SourceTable, start_text: str) -> list[float]:
    """Each row's time in seconds since the forecast's start, checked to increase."""
    start = datetime.strptime(start_text, "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    times = [float(row.time) if not isinstance(row.time, str) else _instant(row.time, table.path, row.line) - start
             for row in table.rows]
    for (a, first), (b, second) in zip(zip(times, table.rows), zip(times[1:], table.rows[1:])):
        if b <= a:
            raise PointReleaseError(f"--source-table {table.path}: line {second.line} is not later than line {first.line}")
    if times[-1] <= 0:
        raise PointReleaseError(f"--source-table {table.path}: the release ends before the forecast starts "
                                f"({start_text} UTC)")
    return times


class PointRelease:
    """The table on one mesh: which cell and level each step's mass goes into."""

    def __init__(self, table: SourceTable, *, mesh: Any, area: Any, start_text: str):
        import numpy as np
        self.table = table
        self.times = seconds_since(table, start_text)
        n = int(mesh.n_cells)
        lat = np.asarray(mesh.arrays["latCell"], dtype=np.float64)[:n]
        lon = np.asarray(mesh.arrays["lonCell"], dtype=np.float64)[:n]
        self.area = np.asarray(area, dtype=np.float64)[:n]
        self.xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        self.radius = EARTH_M
        self._near: dict[tuple[float, float], int] = {}
        self._gpu = None
        self.released_kg, self.outside_kg = 0.0, 0.0
        for row, when in zip(table.rows, self.times):
            cell, far = self._nearest(row.lat, row.lon)
            if far > 1.2 * math.sqrt(self.area[cell]):
                raise PointReleaseError(f"--source-table {table.path} line {row.line}: {row.lat:g}, {row.lon:g} is "
                                        f"{far / 1000:.0f} km outside this forecast's mesh")
        self.piece_m = 0.25 * math.sqrt(float(min(self.area[self._nearest(r.lat, r.lon)[0]] for r in table.rows)))

    def _nearest(self, lat: float, lon: float) -> tuple[int, float]:
        """The nearest cell and its distance in metres, by the chord (which keeps its digits at short range)."""
        import numpy as np
        key = (round(lat, 7), round(lon, 7))
        a, b = math.radians(lat), math.radians(lon)
        here = np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])
        if key not in self._near:
            if self._gpu is not None:
                xp, xyz = self._gpu
                cell = int(xp.argmin(((xyz - xp.asarray(here)[:, None]) ** 2).sum(axis=0)))
            else:
                cell = int(np.argmin(((self.xyz - here[:, None]) ** 2).sum(axis=0)))
            if len(self._near) > 100_000:
                self._near.clear()
            self._near[key] = cell
        cell = self._near[key]
        return cell, self.radius * float(math.sqrt(((self.xyz[:, cell] - here) ** 2).sum()))

    def pieces(self, begin: float, end: float) -> list[tuple[float, float, float, float]]:
        """``(lat, lon, height above ground, kg)`` released in ``[begin, end)``, a moving source cut into pieces a
        quarter of a cell long."""
        out = []
        for (a, first), (b, second) in zip(zip(self.times, self.table.rows), zip(self.times[1:], self.table.rows[1:])):
            t0, t1 = max(a, begin), min(b, end)
            if t1 <= t0 or first.rate_kg_s == 0.0:
                continue
            turn = (second.lon - first.lon + 180.0) % 360.0 - 180.0
            length = self.radius * math.hypot(math.radians(second.lat - first.lat),
                                              math.radians(turn) * math.cos(math.radians(0.5 * (first.lat + second.lat))))
            count = max(1, math.ceil(length * (t1 - t0) / (b - a) / self.piece_m))
            for i in range(count):
                share = (t0 + (i + 0.5) * (t1 - t0) / count - a) / (b - a)
                out.append((first.lat + share * (second.lat - first.lat), first.lon + share * turn,
                            first.height_m + share * (second.height_m - first.height_m),
                            first.rate_kg_s * (t1 - t0) / count))
        return out

    def apply(self, transport: Any, atmosphere: Any, *, rho: Any, z: Any, end: float, dt: float) -> float:
        """Put the mass of the step that ends at ``end`` into the tracer; returns the kilograms released."""
        parts = self.pieces(end - dt, end)
        if not parts:
            return 0.0
        import numpy as np
        host = lambda values: values.get() if hasattr(values, "get") else values
        places = [(row.lat, row.lon) for row in self.table.rows]
        if self._gpu is None and hasattr(z, "get") and len(set(places)) > 1:   # a moving source is looked up every step
            import cupy as cp
            self._gpu = (cp, cp.asarray(self.xyz))
        index = [s.name for s in transport.species].index(self.table.settings["name"])
        q = atmosphere.state.scalars[transport.offset + index]
        into: dict[tuple[int, int], float] = {}
        columns: dict[int, Any] = {}
        for lat, lon, height, kg in parts:
            cell, _far = self._nearest(lat, lon)
            if cell not in columns:
                columns[cell] = np.asarray(host(z[:, cell]), dtype=np.float64)
            above = columns[cell] - columns[cell][0]
            if height >= above[-1]:
                raise PointReleaseError(f"--source-table {self.table.path}: {height:g} m above the ground is over the "
                                        f"model's lid ({above[-1]:.0f} m)")
            level = int(np.searchsorted(above, height, side="right")) - 1
            into[(level, cell)] = into.get((level, cell), 0.0) + kg
        total = 0.0
        for (level, cell), kg in into.items():
            depth = float(columns[cell][level + 1] - columns[cell][level])
            air = float(rho[level, cell]) * depth * float(self.area[cell])
            q[level, cell] += kg / air
            transport.emitted[index, cell] += kg / float(self.area[cell])
            total += kg
        self.released_kg += total
        return total

    def receipt(self) -> dict[str, Any]:
        t = self.table
        return {"schema": "gpuwm-hex.point-release/v1", "table": str(t.path), "table_sha256": t.sha256,
                "settings": dict(t.settings), "waypoints": len(t.rows),
                "release_seconds": [self.times[0], self.times[-1]], "released_kg": self.released_kg,
                "passive": "the tracer changes no weather field"}


def named_physics(arguments: Any) -> bool:
    """Whether the run names its physics itself."""
    return any(getattr(arguments, key, None) for key in ("physics_suite", "physics_namelist", "physics"))


def installed_row(arguments: Any) -> bool:
    """Whether the run names a physics row of its own (one installed beside hex), which reads a table of its own form."""
    from .physics_backend_admission import DEFAULT_BACKEND
    return getattr(arguments, "physics_backend", None) not in (None, DEFAULT_BACKEND, "mpasphys")


#: The boundary layers that publish the eddy diffusivity the tracer is mixed with (MPAS's exch_h, ``kzh``).
CARRIER_PBL = ("bl_mynn", "bl_mynnedmf", "bl_ysu")


def suite_refusal(arguments: Any, config: Any) -> str | None:
    """Why this run's physics cannot carry its ``--source-table``; None when it can, or when no table is given.
    ``config`` is the suite route's configuration (``native_route``), None on the WOOF-ArWen column."""
    if getattr(arguments, "source_table", None) is None or installed_row(arguments):
        return None
    if config is None or config.selectors.get("pbl") not in CARRIER_PBL:
        return not_carried(arguments)
    return None


def not_carried(arguments: Any) -> str:
    """The words for a run whose physics is the WOOF-ArWen column, which holds no tracer to release into."""
    named = getattr(arguments, "physics_suite", None) or getattr(arguments, "physics_backend", None) or "this physics"
    return (f"--source-table {arguments.source_table} was given, but {named} carries no point source. Name a suite that "
            f"carries the tracer: --physics-suite {DEFAULT_SUITE}, mesoscale_reference or hrrrv5")


def prepare_arguments(arguments: Any) -> SourceTable | None:
    """Read ``--source-table`` before anything is downloaded or built, and give a run that names no physics the suite
    that carries the tracer."""
    path = getattr(arguments, "source_table", None)
    if path is None or installed_row(arguments):
        return None
    table = read_table(path)
    if not named_physics(arguments) and getattr(arguments, "physics_backend", None) != "mpasphys":
        arguments.physics_suite = DEFAULT_SUITE
        print(f"woof hex: --source-table: this run takes --physics-suite {DEFAULT_SUITE}, which carries the tracer",
              flush=True)
    return table

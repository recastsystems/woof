"""Nudging: a forecast held to its driving model above the boundary layer while it runs (``--nudge``, off by default).

THE BREAKAGE THIS PREVENTS (0.7.13): a region ran free inside its lateral boundaries for its whole length, so over several
days its large-scale flow left the driving model's, and rain fell in the wrong place; woof had the option and hex did not.

Every boundary file holds the driving model on the whole mesh, not on its edge alone (``lbc_u``, ``lbc_theta``,
``lbc_qv`` at each boundary time), so the run already has what it is to be held to. The tendency is the one of WRF's
four-dimensional data assimilation (Stauffer and Seaman 1990)::

    d theta / dt = W (theta_target - theta) / tau,   the same for the normal wind and, when asked, the vapour

``W`` is 0 below ``from_m`` above the ground, 1 from ``from_m + ramp_m`` on, and 0 in a region's boundary zone, which has
its own relaxation. ``spectral`` keeps the large scales of the difference alone, so the storms the region makes are left to
it: the difference is averaged over cells of a sphere grid (a wind by least squares on the edge normals) and spread by a
Gaussian whose response is one half at the wavelength ``scale_km``. ``grid`` takes the whole difference (it also damps
the storms). The difference is refreshed every ``refresh_s`` on whole multiples of it, so a run continued from a checkpoint
that lies on one takes the same values.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ENV = "WOOF_HEX_NUDGE"
MODES = ("off", "spectral", "grid")
RVORD = 461.6 / 287.0
#: Wavelength of response one half over the standard deviation of the Gaussian: exp(-(2 pi s / L)^2 / 2) = 1/2.
SIGMA_OF_WAVELENGTH = math.sqrt(2.0 * math.log(2.0)) / (2.0 * math.pi)
#: Spacing of the averaging grid in standard deviations, and the variance a hexagon of spacing d adds, over d^2.
BIN_SPACING, HEXAGON_VARIANCE = 1.0, 5.0 / 72.0
#: How far the spread reaches, in standard deviations.
REACH = 2.8


class NudgeRefusal(ValueError):
    """A nudging choice that cannot run."""


@dataclass(frozen=True)
class NudgeConfig:
    mode: str
    directory: str
    scale_km: float = 1000.0
    tau_s: float = 5000.0
    from_m: float = 1500.0
    ramp_m: float = 1500.0
    refresh_s: float = 600.0
    moisture: bool = False

    def __post_init__(self):
        if self.mode not in MODES[1:]:
            raise NudgeRefusal(f"--nudge {self.mode!r} is not one of {', '.join(MODES)}")
        for name, low in (("scale_km", 0.0), ("tau_s", 0.0), ("refresh_s", 0.0), ("ramp_m", 0.0)):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > low):
                raise NudgeRefusal(f"nudging: {name} must be positive, not {getattr(self, name)}")
        if not (math.isfinite(self.from_m) and self.from_m >= 0):
            raise NudgeRefusal(f"nudging: from_m must be 0 or more, not {self.from_m}")
        if self.refresh_s > self.tau_s:
            # A difference held longer than the relaxation time pushes the state past its target at every refresh.
            raise NudgeRefusal(f"nudging: a relaxation time of {self.tau_s:g} s is shorter than the {self.refresh_s:g} s "
                               "for which a difference is held")

    def json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    def sentence(self) -> str:
        scales = (f"scales of {self.scale_km:g} km and longer" if self.mode == "spectral" else "every scale")
        return (f"nudging ({self.mode}): wind and temperature{', and vapour' if self.moisture else ''}, {scales}, toward "
                f"{self.directory} over {self.tau_s:g} s, from {self.from_m:g} m above the ground (whole from "
                f"{self.from_m + self.ramp_m:g} m)")


def from_environment(environ: Mapping[str, str] | None = None) -> NudgeConfig | None:
    text = (os.environ if environ is None else environ).get(ENV, "").strip()
    return NudgeConfig(**json.loads(text)) if text else None


def add_options(parser: Any) -> None:
    group = parser.add_argument_group(
        "nudging", "hold the forecast to its driving model above the boundary layer while it runs (experimental, off by "
                   "default; docs/nudging.md)")
    group.add_argument("--nudge", choices=MODES, default=None,
                       help="spectral: hold the large scales alone (--nudge-scale-km), so storms stay the forecast's own; "
                            "grid: hold every scale; off (default)")
    group.add_argument("--nudge-dir", type=Path, default=None, metavar="DIR",
                       help="the driving model on this mesh, as lbc.*.nc files of `woof hex lbc` (default: --lbc-dir)")
    group.add_argument("--nudge-scale-km", type=float, default=None, metavar="KM",
                       help="spectral: the wavelength held at half strength; longer ones more, shorter ones less "
                            "(default 1000)")
    group.add_argument("--nudge-seconds", type=float, default=None, metavar="S",
                       help="relaxation time (default 5000)")
    group.add_argument("--nudge-from-m", type=float, default=None, metavar="M",
                       help="height above the ground where it begins; whole 1500 m higher (default 1500)")
    group.add_argument("--nudge-moisture", action="store_true", default=False,
                       help="hold the water vapour too (default: wind and temperature)")


def bind(arguments: Any, *, lbc_dir: Path | None, refusal: str | None = None, environ: Any = None) -> NudgeConfig | None:
    """The run's choice from its options, put into the environment that the forecast reads; None without one.
    ``refusal``: why this run's shape has no nudging."""

    env = os.environ if environ is None else environ
    mode = getattr(arguments, "nudge", None)
    details = {"--nudge-dir": "nudge_dir", "--nudge-scale-km": "nudge_scale_km", "--nudge-seconds": "nudge_seconds",
               "--nudge-from-m": "nudge_from_m"}
    named = [word for word, name in details.items() if getattr(arguments, name, None) is not None]
    if getattr(arguments, "nudge_moisture", False):
        named.append("--nudge-moisture")
    if mode in (None, "off"):
        if named:
            raise NudgeRefusal(f"{', '.join(named)} without --nudge spectral or --nudge grid would do nothing")
        if mode == "off":
            env.pop(ENV, None)
        return from_environment(env)
    directory = getattr(arguments, "nudge_dir", None) or lbc_dir
    if directory is None:
        raise NudgeRefusal(f"--nudge {mode} needs the driving model on this mesh: --nudge-dir DIR with the lbc.*.nc files "
                           "`woof hex lbc` writes (a region has them in its --lbc-dir)")
    directory = Path(directory).expanduser().absolute()
    if not sorted(directory.glob("lbc.*.nc")):
        raise NudgeRefusal(f"--nudge {mode}: {directory} holds no lbc.*.nc")
    if refusal is not None:
        raise NudgeRefusal(f"--nudge {mode}: {refusal}")
    tau = getattr(arguments, "nudge_seconds", None)
    values = {"mode": mode, "directory": str(directory), "moisture": bool(getattr(arguments, "nudge_moisture", False)),
              "scale_km": getattr(arguments, "nudge_scale_km", None), "tau_s": tau,
              "from_m": getattr(arguments, "nudge_from_m", None),
              "refresh_s": None if tau is None else min(600.0, float(tau) / 8.0)}
    config = NudgeConfig(**{name: value for name, value in values.items() if value is not None})
    env[ENV] = config.json()
    return config


def sphere_points(spacing_m: float, radius_m: float) -> np.ndarray:
    """Unit vectors of an even grid on the sphere (a Fibonacci lattice) with about ``spacing_m`` between neighbours."""
    count = max(12, int(round(4.0 * math.pi * radius_m ** 2 / (spacing_m ** 2 * math.sqrt(3.0) / 2.0))))
    i = np.arange(count, dtype=np.float64)
    z = 1.0 - (2.0 * i + 1.0) / count
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    ring = np.sqrt(1.0 - z * z)
    return np.stack([ring * np.cos(angle), ring * np.sin(angle), z], axis=1)


class LargeScales:
    """The large scales of a field at points on the sphere: averages over a coarse even grid, spread by a Gaussian.

    ``normals`` (edges): the values are the components of a wind along these unit vectors; each average is then the wind
    whose components fit them best, and the result is its component along them again. A constant (a constant wind) passes
    unchanged. ``reduce`` (a rank that holds a part of the points) adds a float64 array over the ranks: every average is the
    whole mesh's, so the result has no seam."""

    def __init__(self, points: np.ndarray, weight: np.ndarray, *, wavelength_m: float, radius_m: float,
                 normals: np.ndarray | None = None, cp: Any = None, reduce: Any = None):
        from scipy.spatial import cKDTree

        points = points / np.linalg.norm(points, axis=1, keepdims=True)
        sigma = wavelength_m * SIGMA_OF_WAVELENGTH
        spacing = BIN_SPACING * sigma
        spread = math.sqrt(sigma ** 2 - HEXAGON_VARIANCE * spacing ** 2)
        grid = sphere_points(spacing, radius_m)
        self.reduce = reduce
        whole = (lambda value: np.asarray(value)) if reduce is None else reduce
        owner = cKDTree(grid).query(points)[1]

        def total(values):
            return np.bincount(owner, weights=values, minlength=len(grid))

        # The rows of one table: the area, the place and, for a wind, the products of the normals' components.
        pairs = [(a, b) for a in range(3) for b in range(3)] if normals is not None else []
        table = whole(np.stack([total(weight), *(total(weight * points[:, a]) for a in range(3)),
                                *(total(weight * normals[:, a] * normals[:, b]) for a, b in pairs)]))
        used = np.flatnonzero(table[0] > 0)
        self.bins = int(used.size)
        owner = np.searchsorted(used, owner)
        table = table[:, used]
        order = np.argsort(owner, kind="stable")
        start = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=self.bins))])
        area = table[0]
        # An average stands at the mean place of its points, which at a region's edge is not the middle of its cell.
        middle = table[1:4].T / np.linalg.norm(table[1:4].T, axis=1, keepdims=True)
        reach = 2.0 * math.sin(min(REACH * spread / radius_m, math.pi) / 2.0)
        near = cKDTree(middle)
        count = min(self.bins, 64)
        distance, index = near.query(points, k=count, distance_upper_bound=reach)
        distance, index = distance.reshape(len(points), -1), index.reshape(len(points), -1)
        found = index < self.bins
        width = max(1, int(found.sum(axis=1).max()))
        distance, index, found = distance[:, :width], index[:, :width], found[:, :width]
        # A point out of reach of every average (it cannot be of its own by construction, but for rounding) takes its own.
        lone = ~found.any(axis=1)
        index = np.where(found, index, 0)
        factor = np.where(found, np.exp(-0.5 * (np.where(found, distance, 0.0) * radius_m / spread) ** 2) * area[index], 0.0)
        index[lone, 0], factor[lone, 0] = owner[lone], 1.0
        factor /= factor.sum(axis=1, keepdims=True)
        share = weight[order] / area[owner[order]]
        self.vector = normals is not None
        if self.vector:
            moment = (table[4:] / area).T.reshape(self.bins, 3, 3)
            inverse = np.linalg.pinv(moment, rcond=0.05, hermitian=True)
            # into[s, :]: what one edge adds to its average wind.
            into = share[:, None] * np.einsum("sab,sb->sa", inverse[owner[order]], normals[order])
            self.host = (order, start, index, factor, into, normals)
        else:
            self.host = (order, start, index, factor, share[:, None], np.ones((len(points), 1)))
        self.cp = cp
        if cp is not None:
            order, start, index, factor, into, back = self.host
            self.device = (cp.asarray(order.astype(np.int32)), cp.asarray(start.astype(np.int32)),
                           cp.asarray(np.ascontiguousarray(index.T).astype(np.int32)),
                           cp.asarray(np.ascontiguousarray(factor.T).astype(np.float32)),
                           cp.asarray(np.ascontiguousarray(into.T).astype(np.float32)),
                           cp.asarray(np.ascontiguousarray(back.T).astype(np.float32)))
            self.module = cp.RawModule(code=_SOURCE)

    def on_host(self, values: np.ndarray) -> np.ndarray:
        """The same arithmetic with numpy, for one ``(level, point)`` array."""
        order, start, index, factor, into, back = self.host
        owner = np.repeat(np.arange(self.bins), np.diff(start))
        mean = np.zeros((into.shape[1], values.shape[0], self.bins))
        for part in range(into.shape[1]):
            for level in range(values.shape[0]):
                mean[part, level] = np.bincount(owner, weights=values[level, order] * into[:, part], minlength=self.bins)
        if self.reduce is not None:
            mean = self.reduce(mean)
        return np.einsum("plnk,nk,np->ln", mean[:, :, index], factor, back)

    def __call__(self, values: Any) -> None:
        """Replace ``values[level, point]`` (C-contiguous float32 on the card) by its large scales."""
        cp, (order, start, index, factor, into, back) = self.cp, self.device
        levels, points = (int(n) for n in values.shape)
        parts = int(into.shape[0])
        mean = cp.empty((parts, levels, self.bins), dtype=cp.float32)
        self.module.get_function("nudge_average")(
            (((levels * self.bins) + 127) // 128,), (128,),
            (np.int32(levels), np.int32(points), np.int32(self.bins), np.int32(parts), order, start, into, values, mean))
        if self.reduce is not None:
            mean = cp.asarray(self.reduce(cp.asnumpy(mean).astype(np.float64)).astype(np.float32))
        self.module.get_function("nudge_spread")(
            (((levels * points) + 127) // 128,), (128,),
            (np.int32(levels), np.int32(points), np.int32(self.bins), np.int32(parts), np.int32(index.shape[0]),
             index, factor, back, mean, values))


_SOURCE = r"""
extern "C" __global__ void nudge_average(const int nl, const int np, const int nb, const int parts, const int *order,
                                         const int *start, const float *into, const float *x, float *mean) {
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= nl * nb) return;
    const int level = job / nb, bin = job % nb;
    double sum[3] = {0.0, 0.0, 0.0};
    for (int s = start[bin]; s < start[bin + 1]; ++s) {
        const double value = (double)x[(long long)level * np + order[s]];
        for (int p = 0; p < parts; ++p) sum[p] += value * (double)into[(long long)p * np + s];
    }
    for (int p = 0; p < parts; ++p) mean[((long long)p * nl + level) * nb + bin] = (float)sum[p];
}
extern "C" __global__ void nudge_spread(const int nl, const int np, const int nb, const int parts, const int width,
                                        const int *index, const float *factor, const float *back, const float *mean,
                                        float *x) {
    const long long job = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= (long long)nl * np) return;
    const int level = (int)(job / np), point = (int)(job % np);
    float total = 0.0f;
    for (int p = 0; p < parts; ++p) {
        float sum = 0.0f;
        for (int k = 0; k < width; ++k)
            sum += factor[(long long)k * np + point] * mean[((long long)p * nl + level) * nb + index[(long long)k * np + point]];
        total += sum * back[(long long)p * np + point];
    }
    x[job] = total;
}
"""


#: What is done to each value on the card: reads, writes, the statement, the kernel's name.
KERNELS = {
    "mix": ("float32 before, float32 after, float32 w", "float32 y", "y = before + w * (after - before);", "hex_nudge_mix"),
    "less_theta": ("float32 theta_m, float32 qv, float32 r", "float32 y", "y = y - theta_m / (1.0f + r * qv);",
                   "hex_nudge_theta"),
    "less": ("float32 x", "float32 y", "y = y - x;", "hex_nudge_less"),
    "force_theta": ("float32 rho, float32 qv, float32 r, float32 weight, float32 d", "float32 y",
                    "y = y + rho * weight * (1.0f + r * qv) * d;", "hex_nudge_force_theta"),
    "force": ("float32 rho, float32 weight, float32 d", "float32 y", "y = y + rho * weight * d;", "hex_nudge_force"),
    "force_vapour": ("float32 rho, float32 theta_m, float32 qv, float32 r, float32 weight, float32 d",
                     "float32 q, float32 y",
                     "const float s = rho * weight * d; q = q + s; y = y + s * r * theta_m / (1.0f + r * qv);",
                     "hex_nudge_force_vapour"),
}


class Nudging:
    """The tendencies one card adds to its held physics tendencies at every step.

    ``part`` (one rank of several): ``mesh`` is the rank's own, its owned cells and edges first; ``cells`` and ``edges``
    are the places in the whole mesh of those it forces, of which it owns the first ``owned_cells`` and ``owned_edges``,
    and ``allreduce`` adds a float64 array over the ranks. A cell counts once in every average, on the rank that owns it."""

    def __init__(self, config: NudgeConfig, *, mesh: Any, vertical: Any, start: datetime, names: Any, cp: Any,
                 part: Any = None):
        from .lbc_stream import series_document

        self.config, self.cp, self.start, self.names, self.part = config, cp, start, tuple(names), part
        arrays, here, sides = mesh.arrays, int(mesh.n_cells), int(mesh.n_edges)
        self.cells, self.edges = (here, sides) if part is None else (len(part.cells), len(part.edges))
        radius = float(mesh.attrs.get("sphere_radius", 6371229.0))
        zgrid = vertical.zgrid
        zgrid = np.asarray(cp.asnumpy(zgrid) if isinstance(zgrid, cp.ndarray) else zgrid, np.float64)[:, :here]
        height = 0.5 * (zgrid[1:] + zgrid[:-1]) - zgrid[0]
        weight = np.clip((height - config.from_m) / config.ramp_m, 0.0, 1.0)
        if "bdyMaskCell" in arrays:
            weight = np.where(np.asarray(arrays["bdyMaskCell"])[None, :here] > 0, 0.0, weight)
        pairs = np.asarray(arrays["cellsOnEdge"], np.int64)[:self.edges]   # from 0; a missing cell is negative or the pad
        inside = np.all((pairs >= 0) & (pairs < here), axis=1)
        safe = np.where(inside[:, None], pairs, 0)
        on_edges = np.where(inside[None, :], np.minimum(weight[:, safe[:, 0]], weight[:, safe[:, 1]]), 0.0)
        if part is not None:   # the rim of a rank's halo: an edge with one of its cells here takes that cell's
            one = np.flatnonzero(~inside & ((pairs >= 0) & (pairs < here)).any(axis=1))
            on_edges[:, one] = weight[:, np.where((pairs[one, 0] >= 0) & (pairs[one, 0] < here), pairs[one, 0], pairs[one, 1])]
        on_edges = on_edges[:, :self.edges]
        self.cell_weight = cp.asarray(np.ascontiguousarray(weight[:, :self.cells] / config.tau_s).astype(np.float32))
        self.edge_weight = cp.asarray(np.ascontiguousarray(on_edges / config.tau_s).astype(np.float32))
        self.cell_filter = self.edge_filter = None
        owned = (self.cells, self.edges) if part is None else (int(part.owned_cells), int(part.owned_edges))
        if config.mode == "spectral":
            places = np.stack([np.asarray(arrays[n], np.float64)[:self.cells] for n in ("xCell", "yCell", "zCell")], axis=1)
            area = np.asarray(arrays["areaCell"], np.float64)[:self.cells]
            if radius <= 2.0 or area.max() < 1.0:
                area = area * 6371229.0 ** 2 / max(radius, 1.0) ** 2
                radius = 6371229.0
            coarsest = math.sqrt(float(area.max()) * 2.0 / math.sqrt(3.0))
            reduce = None if part is None else part.allreduce
            short = config.scale_km * 1000.0 * SIGMA_OF_WAVELENGTH < coarsest
            if (reduce(np.array([float(short)]))[0] if reduce is not None else short):   # every rank says it, or none
                raise NudgeRefusal(f"--nudge-scale-km {config.scale_km:g} is too short for cells of {coarsest / 1000:.0f} km: "
                                   f"name {math.ceil(coarsest / SIGMA_OF_WAVELENGTH / 1000):d} or more, or --nudge grid")
            unit = places / np.linalg.norm(places, axis=1, keepdims=True)
            area = np.where(np.arange(self.cells) < owned[0], area, 0.0)
            self.cell_filter = LargeScales(unit, area, wavelength_m=config.scale_km * 1000.0, radius_m=radius, cp=cp,
                                           reduce=reduce)
            where = np.stack([np.asarray(arrays[n], np.float64)[:self.edges] for n in ("xEdge", "yEdge", "zEdge")], axis=1)
            where /= np.linalg.norm(where, axis=1, keepdims=True)
            angle = np.asarray(arrays["angleEdge"], np.float64)[:self.edges]
            lon = np.arctan2(where[:, 1], where[:, 0])
            lat = np.arcsin(np.clip(where[:, 2], -1.0, 1.0))
            east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=1)
            north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=1)
            normal = np.cos(angle)[:, None] * east + np.sin(angle)[:, None] * north
            size = (np.asarray(arrays["dcEdge"], np.float64) * np.asarray(arrays["dvEdge"], np.float64))[:self.edges]
            size = np.where(np.arange(self.edges) < owned[1], size, 0.0)
            self.edge_filter = LargeScales(where, size, wavelength_m=config.scale_km * 1000.0, radius_m=radius,
                                           normals=normal, cp=cp, reduce=reduce)
        self.directory = Path(config.directory)
        document = series_document(self.directory)
        if document is None:
            from .lbc import read_lbc_valid_time
            rows = [(read_lbc_valid_time(path), path) for path in sorted(self.directory.glob("lbc.*.nc"))]
        else:
            rows = [(datetime.strptime(text, "%Y-%m-%d_%H:%M:%S"), None) for text in document["valid_times"]]
        self.times = sorted(rows, key=lambda row: row[0])
        self.held: dict[int, Any] = {}
        self.window = None
        self.theta = self.wind = self.vapour = None
        self.fields_of = None
        (self._mix, self._less_theta, self._less, self._force_theta, self._force, self._force_vapour) = (
            cp.ElementwiseKernel(*KERNELS[name]) for name in ("mix", "less_theta", "less", "force_theta", "force",
                                                              "force_vapour"))
        self.record = {**asdict(config), "first_target": str(self.times[0][0]), "last_target": str(self.times[-1][0]),
                       "targets": len(self.times), "steps": 0, "refreshes": 0, "ended": None,
                       "averages": None if self.cell_filter is None else self.cell_filter.bins}
        self.speaks = part is None or part.rank == 0
        if self.speaks:
            print(config.sentence(), flush=True)

    def _file(self, number: int) -> Any:
        """Boundary file ``number``; the two around the present time stay on the host."""
        if number not in self.held:
            from .lbc import read_lbc_file, read_lbc_file_shared
            from .lbc_stream import wait_file
            when, path = self.times[number]
            path = path or wait_file(self.directory, when.strftime("%Y-%m-%d_%H:%M:%S"))
            if self.part is None:
                values = read_lbc_file_shared(path)
            else:
                rows = {name: (np.asarray(places, np.int64), int(count)) for name, places, count in (
                    ("cell", self.part.cells, self.part.whole_cells), ("edge", self.part.edges, self.part.whole_edges))}
                values = read_lbc_file(path, rows=lambda name: rows["edge" if name == "lbc_u" else "cell"])
            if values.n_cells != self.cells or values.n_edges != self.edges:
                raise NudgeRefusal(f"{path} holds {values.n_cells} cells and {values.n_edges} edges; this mesh has "
                                   f"{self.cells} and {self.edges}")
            self.held[number] = values
        return self.held[number]

    def _target(self, name: str, before: int, after: int, share: float) -> Any:
        cp = self.cp
        low = cp.asarray(np.asarray(self._file(before).fields[name], np.float32)).T
        if share == 0.0:
            return cp.ascontiguousarray(low)
        high = cp.asarray(np.asarray(self._file(after).fields[name], np.float32)).T
        out = cp.empty(low.shape, dtype=cp.float32)
        self._mix(low, high, np.float32(share), out)
        return out

    def _refresh(self, when: datetime, theta_m: Any, qv: Any, wind: Any) -> None:
        times = [row[0] for row in self.times]
        after = next((i for i, value in enumerate(times) if value > when), len(times) - 1)
        before = max(0, after - 1) if times[after] > when else after
        for number in [n for n in self.held if n not in (before, after)]:
            del self.held[number]
        span = (times[after] - times[before]).total_seconds()
        share = 0.0 if span <= 0 else (when - times[before]).total_seconds() / span
        self.theta = self.wind = self.vapour = None   # the old differences go before the new ones take their room
        theta = self._target("lbc_theta", before, after, share)
        self._less_theta(theta_m, qv, np.float32(RVORD), theta)
        if self.cell_filter is not None:
            self.cell_filter(theta)
        self.theta = theta
        speed = self._target("lbc_u", before, after, share)
        self._less(wind, speed)
        if self.edge_filter is not None:
            self.edge_filter(speed)
        self.wind = speed
        if self.config.moisture:
            vapour = self._target("lbc_qv", before, after, share)
            self._less(qv, vapour)
            if self.cell_filter is not None:
                self.cell_filter(vapour)
            self.vapour = vapour
        self.record["refreshes"] += 1

    def apply(self, held: Any, *, density: Any, theta_m: Any, scalars: Any, rho_edge: Any, normal_velocity: Any,
              time_seconds: float) -> None:
        """Add this step's share to ``held.rho_theta``, ``held.rho_u`` and, with moisture, the vapour's tendency."""
        when = self.start + timedelta(seconds=float(time_seconds))
        if when < self.times[0][0]:
            return
        if when >= self.times[-1][0]:
            if self.record["ended"] is None:
                self.record["ended"] = str(when)
                self.theta = self.wind = self.vapour = None
                self.held.clear()
                if self.speaks:
                    print(f"nudging: ends at {when}; the last target is {self.times[-1][0]}", flush=True)
            return
        nc, ne, vapour = self.cells, self.edges, self.names.index("qv")
        qv, theta_m = scalars[vapour, :, :nc], theta_m[:, :nc]
        window = math.floor(float(time_seconds) / self.config.refresh_s + 1e-9)
        if window != self.window or self.theta is None:
            self._refresh(when, theta_m, qv, normal_velocity[:, :ne])
            self.window = window
        r = np.float32(RVORD)
        self._force_theta(density[:, :nc], qv, r, self.cell_weight, self.theta, held.rho_theta[:, :nc])
        self._force(rho_edge[:, :ne], self.edge_weight, self.wind, held.rho_u[:, :ne])
        if self.vapour is not None:
            self._force_vapour(density[:, :nc], theta_m, qv, r, self.cell_weight, self.vapour,
                               held.scalars[vapour, :, :nc], held.rho_theta[:, :nc])
        self.record["steps"] += 1


def build(*, mesh: Any, vertical: Any, start: datetime | str, names: Any, cp: Any, part: Any = None) -> Nudging | None:
    config = from_environment()
    if isinstance(start, str):
        start = datetime.strptime(start, "%Y-%m-%d_%H:%M:%S")
    return None if config is None else Nudging(config, mesh=mesh, vertical=vertical, start=start, names=names, cp=cp,
                                               part=part)

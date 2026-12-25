"""``woof surge``: storm surge and coastal flooding from a finished forecast.

Winds and pressure come from the forecast's own output files, the sea floor and the coast from NOAA's
ETOPO 2022, fetched for the forecast's area.  A JSON case file (README.md in this folder) replaces both.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

ETOPO = ("https://www.ngdc.noaa.gov/thredds/ncss/grid/global/ETOPO2022/30s/30s_surface_elev_netcdf/"
         "ETOPO_2022_v1_30s_N90W180_surface.nc?var=z&north={north:.4f}&south={south:.4f}"
         "&west={west:.4f}&east={east:.4f}&horizStride=1&accept=netcdf")
#: The same grid from NOAA CoastWatch: every second point of the 15 arc-second release.
ETOPO_COASTWATCH = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.nc?"
                    "z%5B({south:.4f}):2:({north:.4f})%5D%5B({west:.4f}):2:({east:.4f})%5D")
#: ETOPO's own spacing is about 0.9 km, so a finer surge grid only interpolates it.
DEFAULT_SPACING_KM = 1.0


def _say(text):
    print(f"woof surge: {text}", flush=True)


def forecast_files(source: Path, domain: int) -> list[Path]:
    """The history files of one domain in a run folder, or the one file named."""
    from woof.io.wrfout import iter_wrfout_files
    source = Path(source)
    if source.is_file():
        return [source]
    files = iter_wrfout_files(source, f"wrfout_d{domain:02d}_*", include_temporaries=False)
    if not files:
        raise FileNotFoundError(f"no wrfout_d{domain:02d}_* files under {source}: name a finished forecast's "
                                "output folder, or another grid with --domain")
    # A run folder can hold the same time twice (a copy beside the original): the first path is kept.
    return list({path.name: path for path in reversed(files)}.values())[::-1]


def etopo_box(grid: dict) -> dict:
    """The area to fetch: the surge grid and a small margin, in ETOPO's own -180 to 180 longitudes."""
    shift = 360. * round((grid["west"] + grid["east"]) / 720.)
    box = dict(south=grid["south"] - .05, north=grid["north"] + .05,
               west=grid["west"] - shift - .05, east=grid["east"] - shift + .05)
    if box["west"] < -180. or box["east"] > 180.:
        raise ValueError("this forecast crosses 180 degrees longitude, where the ETOPO service stops; give the "
                         "sea floor as a NetCDF file with --bathymetry")
    return box


COASTWATCH_PREFIX = "etopo2022-15s-by-2_"


def etopo_axes(path: Path) -> dict:
    """The two hosts name the same axes differently."""
    long = Path(path).name.startswith(COASTWATCH_PREFIX)
    return dict(latitude="latitude", longitude="longitude") if long else dict(latitude="lat", longitude="lon")


def fetch_etopo(box: dict, cache: Path, *, opener=None, wait=time.sleep) -> Path:
    """One NetCDF of NOAA ETOPO 2022 (30 arc-second surface elevation) for ``box``, kept for reruns."""
    from urllib.error import HTTPError, URLError
    from urllib.request import urlopen
    area = "_".join(f"{box[k]:.4f}" for k in ("west", "east", "south", "north")) + ".nc"
    hosts = {Path(cache) / ("etopo2022-30s_" + area): ETOPO.format(**box),
             Path(cache) / (COASTWATCH_PREFIX + area): ETOPO_COASTWATCH.format(**box)}
    for target in hosts:
        if target.is_file():
            return target
    Path(cache).mkdir(parents=True, exist_ok=True)
    _say(f"fetching the sea floor for {box['south']:.1f} to {box['north']:.1f} N, "
         f"{box['west']:.1f} to {box['east']:.1f} E from NOAA")
    failure = {}
    for attempt in range(6):
        target, url = list(hosts.items())[attempt % 2]
        if attempt >= 2:
            wait(5 * attempt)
        try:
            with (opener or urlopen)(url, timeout=120) as response:
                data = response.read()
            if data[:3] != b"CDF" and data[1:4] != b"HDF":
                raise ValueError("the reply is not a NetCDF file")
            temporary = target.with_suffix(f".{os.getpid()}.part")
            temporary.write_bytes(data)
            temporary.replace(target)
            return target
        except (HTTPError, URLError, OSError, ValueError) as error:
            failure[url] = error
    raise RuntimeError("the sea floor could not be fetched; try again, or give a NetCDF file with --bathymetry. "
                       + " ".join(f"{url}: {error}." for url, error in failure.items()))


def forecast_case(source: Path, out: Path, *, domain: int, spacing_km: float, output_hours: float,
                  bathymetry: Path | None, elevation: str, datum: str, water_level: float) -> Path:
    """Write the case file for a finished forecast: forcing, sea floor, grid and controls."""
    import math
    from .driver import _call, _native
    files = [str(path.resolve()) for path in forecast_files(source, domain)]
    folder = out / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "request.json").write_text(json.dumps({"files": files}, indent=2) + "\n")
    _say(f"reading wind and pressure from {len(files)} forecast file{'s' if len(files) > 1 else ''}")
    _call([_native("rw_bathy", "GPUWM_RW_BATHY"), "forecast", folder / "request.json", folder],
          log=folder / "forecast.log")
    found = json.loads((folder / "forecast.json").read_text())
    grid = found["grid"]
    middle = math.radians(.5 * (grid["south"] + grid["north"]))
    degrees = spacing_km / 111.195
    grid.update(ny=max(3, round((grid["north"] - grid["south"]) / degrees) + 1),
                nx=max(3, round((grid["east"] - grid["west"]) * math.cos(middle) / degrees) + 1))
    if bathymetry is None:
        cache = Path(os.environ.get("WOOF_SURGE_CACHE", Path.home() / ".woof" / "cache" / "surge"))
        path = fetch_etopo(etopo_box(grid), cache)
        shift = 360. * round((grid["west"] + grid["east"]) / 720.)
        if shift:  # the case is written in the sea-floor file's longitudes; the forcing reader follows
            grid.update(west=grid["west"] - shift, east=grid["east"] - shift)
        # CoastWatch's copy of the same metres carries no units attribute.
        floor = dict(path=str(path), elevation="z", elevation_units="m", vertical_datum="EGM2008 geoid, close to mean sea level",
                     source="NOAA NCEI ETOPO 2022, doi:10.25921/fd45-gt74", license="CC0-1.0", **etopo_axes(path))
    else:
        floor = dict(path=str(Path(bathymetry).resolve()), elevation=elevation, vertical_datum=datum,
                     source=str(bathymetry), license="supplied by the user", latitude="lat", longitude="lon")
    case = dict(
        grid=grid, bathymetry=floor,
        forcing=dict(path=str((folder / "forcing.nc").resolve()), latitude="latitude", longitude="longitude",
                     time="time", u10="U10", v10="V10", pressure="MSLP",
                     source=f"forecast output in {source}", license="the user's own forecast"),
        duration_seconds=found["duration_seconds"], output_interval_seconds=3600. * output_hours,
        initial_water_level_m=water_level)
    (folder / "case.json").write_text(json.dumps(case, indent=2) + "\n")
    _say(f"grid {grid['nx']} x {grid['ny']} at {spacing_km:g} km for {found['duration_seconds'] / 3600:g} h")
    return folder / "case.json"


def surge_main(args) -> int:
    from .driver import finish, run
    source, out = args.source, args.out
    if out is None:
        out = (source if source.is_dir() else source.parent) / "surge"
    out = Path(out).resolve()
    try:
        if args.finish:
            case = source if source.suffix.lower() == ".json" else out / "inputs" / "case.json"
            receipt = finish(case, out, render=not args.no_maps)
        else:
            case = source if source.suffix.lower() == ".json" else forecast_case(
                source, out, domain=args.domain, spacing_km=args.spacing_km, output_hours=args.output_hours,
                bathymetry=args.bathymetry, elevation=args.elevation_name, datum=args.datum,
                water_level=args.water_level)
            receipt = run(case, out, render=not args.no_maps)
    except (RuntimeError, OSError, ValueError) as error:
        # Every stage names what stopped it; a traceback buries that line.
        print(f"woof surge: {error}", file=sys.stderr, flush=True)
        return 1
    _say(f"highest water {receipt['max_water_level_anomaly_m']:.2f} m above the starting level; "
         f"{receipt['peak_wet_land_cells']} land cells flooded at the worst time")
    _say(f"water levels and flooding: {out / 'surge.nc'}")
    for image in receipt["images"]:
        _say(f"map: {image}")
    return 0


def _positive(text):
    import math
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(text)
    return value


def register_cli(subparsers):
    p = subparsers.add_parser(
        "surge", help="storm surge and coastal flooding from a finished forecast",
        description="Storm surge and coastal flooding on the GPU, driven by a finished forecast's wind and "
                    "pressure. The sea floor and coast (NOAA ETOPO 2022) are fetched for the forecast's area. "
                    "Tides, waves and river water are not included.")
    p.add_argument("source", type=Path,
                   help="a finished forecast's folder, one wrfout file with several times, or a surge case .json")
    p.add_argument("--out", type=Path, help="output folder (default: surge/ inside the forecast folder)")
    p.add_argument("--domain", type=int, default=1, help="which forecast grid drives it (default 1, the largest)")
    p.add_argument("--spacing-km", type=_positive, default=DEFAULT_SPACING_KM,
                   help="surge grid spacing in km (default 1; the ETOPO sea floor resolves about 0.9)")
    p.add_argument("--output-hours", type=_positive, default=1., help="hours between water-level frames (default 1)")
    p.add_argument("--water-level", type=float, default=0.,
                   help="starting water level in m above the sea floor's datum, for a high tide (default 0)")
    p.add_argument("--bathymetry", type=Path,
                   help="your own sea floor: NetCDF with 1-D lat and lon, metres, positive upward")
    p.add_argument("--elevation-name", default="z", help="its elevation variable (default z)")
    p.add_argument("--datum", default="supplied by the user", help="its vertical datum, written into the output")
    p.add_argument("--no-maps", action="store_true", help="write the NetCDF only")
    p.add_argument("--finish", action="store_true",
                   help="write products and maps again from a run that already integrated")
    p.set_defaults(func=surge_main)

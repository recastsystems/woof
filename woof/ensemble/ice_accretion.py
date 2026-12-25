"""CUDA driver for explicitly labelled saved-frame FRAM accumulations."""
from pathlib import Path
import numpy as np
from woof.certify.kernel_manifest import record_module

FIELDS = ("freezing_rain_total", "ice_accretion_horizontal", "ice_accretion")
CONTRACT = {
    "method": "saved-frame-right-endpoint",
    "precipitation": "interval difference of RAINNC + RAINC + RAINSH, mm",
    "precipitation_type": "lowest-level microphysics fall flux, liquid fraction >= 0.7, rate >= 0.1 mm/h",
    "surface_gate": "T2 <= 273.15 K, or TSK < 273.15 K with T2 < 276.15 K",
    "amount": ("the interval's liquid where the type at its end is freezing rain, or a rain-snow mix or no type with T2 <= "
               "273.15 K; its frozen water (interval change of SNOWNC + GRAUPELNC) is sleet or snow"),
    "wetbulb": "pressure-aware psychrometric bisection over water, endpoint T2/Q2/PSFC",
    "ice_model": "FRAM equations (1)-(8), doi:10.1175/WAF-D-15-0118.1",
    "ice_accretion": "equivalent radial ice, mm, 0.394 * elevated horizontal ice",
    "calibration": "FRAM hourly continuous freezing rain >= 0.5 mm/h; other rates/intervals are extrapolation",
    "losses": "gross accretion; no melt, shedding, sublimation or ground icing",
    "missing": "no zero fill across missing inputs or unobserved start",
}


def memory_plan(shape):
    """One serialized callback workspace per device and geometry."""
    from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
    names = ("T2", "Q2", "PSFC", "U10", "V10", "QRAIN", "QSNOW", "TSK", "QGRAUP",
             "SNOWNC", "GRAUPELNC", "zero", "previous_rain", "frozen", "previous_frozen", *FIELDS, "liquid_out", "horizontal_out",
             "radial_out", "wetbulb_out", "rate_out")
    return BatchMemoryPlan(tuple(BatchArraySpec(f"ice:{n}", tuple(shape), "shared") for n in names), reserved_bytes=0)


class SavedFrameIce:
    """Only CUDA launch and storage here; weather arithmetic lives in CUDA."""
    def __init__(self, array_module):
        self.xp = array_module
        self.history = {}
        self.kernels = {}
        self.intervals = set()
        self.last_interval = None
        self.workspaces = {}

    def invalidate(self, key):
        self.last_interval = None
        prior = self.history.get(key)
        if prior is not None:
            for name in FIELDS:
                prior[name].fill(np.nan)

    def _kernel(self, device):
        if device not in self.kernels:
            source = (Path(__file__).parents[1] / "core/kernels/ice_accretion.cu").read_text()
            module = self.xp.RawModule(code=source, options=("--std=c++17",))
            self.kernels[device] = module.get_function("saved_frame_ice")
            record_module("woof.ensemble.ice_accretion:saved-frame", source=source,
                          options=("--std=c++17",), module=module)
        return self.kernels[device]

    def submit(self, key, tick, fields, rain):
        xp = self.xp
        # The sampling interval THIS submission accumulated over (None for a
        # member's first frame): a frame's product records its own members'
        # intervals, not the collector's running set, which depends on the
        # order members reach their frames (native pack vs ordinary runner).
        self.last_interval = None
        required = ("T2", "Q2", "PSFC", "U10", "V10", "QRAIN", "QSNOW")
        if not all(name in fields for name in required):
            # Returning no diagnostic lets the native manifest name it as
            # unavailable rather than constructing a false zero ice hazard.
            self.invalidate(key)
            return {}
        shape = rain.shape
        device = int(xp.cuda.runtime.getDevice())
        workspace_key = (device, tuple(shape))
        if workspace_key not in self.workspaces:
            from woof.ensemble.batch_storage import BatchStorage
            self.workspaces[workspace_key] = BatchStorage(memory_plan(shape), 1, array_module=xp,
                available_bytes=int(xp.cuda.runtime.memGetInfo()[0]))
        buffers = self.workspaces[workspace_key].arrays
        get = lambda name: buffers[f"ice:{name}"]
        def surface(name):
            value = fields[name]
            if value.ndim == 3:
                value = value[0]
            if value.shape != shape:
                raise ValueError(f"saved-frame ice {name} grid differs from precipitation")
            target = get(name)
            if isinstance(value, np.ndarray):
                target.set(np.ascontiguousarray(value, dtype=np.float32))
            else:
                xp.copyto(target, value)
            return target
        inputs = {name: surface(name) for name in required}
        zero = get("zero")
        zero.fill(0)
        skin = surface("TSK") if "TSK" in fields else inputs["T2"]
        graupel = surface("QGRAUP") if "QGRAUP" in fields else zero
        # The model's frozen water (SNOWNC + GRAUPELNC): a cold mix or untyped interval's liquid is freezing rain
        # (TYPED LIQUIDS, ens-ptype check r3 defect 2); without the snow counter that liquid is left out as before.
        have_frozen = "SNOWNC" in fields
        frozen = get("frozen")
        if have_frozen:
            xp.copyto(frozen, surface("SNOWNC"))
            if "GRAUPELNC" in fields:
                frozen += surface("GRAUPELNC")
        else:
            frozen.fill(0)
        prior = self.history.get(key)
        if prior is not None and tick <= prior["tick"]:
            raise ValueError("saved-frame ice clock must advance; duplicate output would double accretion")
        if prior is None:
            # A missing t=0 frame cannot be recovered from the first hourly
            # precipitation/type sample. Keep that uncertainty visible.
            previous_rain = get("previous_rain")
            xp.copyto(previous_rain, rain)
            previous_frozen = get("previous_frozen")
            xp.copyto(previous_frozen, frozen)
            previous = tuple(get(name) for name in FIELDS)
            for value in previous:
                value.fill(0 if tick == 0 else xp.nan)
            hours = 0.0
        else:
            hours = (tick-prior["tick"]) / 3_600_000_000
            self.intervals.add(hours)
            self.last_interval = hours
            previous_rain = get("previous_rain")
            previous_rain.set(prior["rain"])
            previous_frozen = get("previous_frozen")
            previous_frozen.set(prior["frozen"]) if prior.get("frozen") is not None else previous_frozen.fill(np.nan)
            previous = tuple(get(name) for name in FIELDS)
            for name, value in zip(FIELDS, previous):
                value.set(prior[name])
        outputs = tuple(get(name+"_out") for name in ("liquid", "horizontal", "radial", "wetbulb", "rate"))
        count = int(rain.size)
        self._kernel(device)(
            ((count+255)//256,), (256,),
            (rain, previous_rain, *previous,
             inputs["T2"], skin, inputs["Q2"], inputs["PSFC"], inputs["U10"], inputs["V10"],
             inputs["QRAIN"], inputs["QSNOW"], graupel, frozen, previous_frozen, *outputs,
             np.uint64(count), np.float64(hours), np.int32("TSK" in fields), np.int32(have_frozen)))
        # Without the snow counter the frozen plane is left out, not stored as None: the collector receipt sums every
        # history array's bytes, and a None stopped finish_run (AttributeError) for a member frame with the ice inputs
        # and no SNOWNC. The next frame reads its absence as before (previous_frozen NaN).
        self.history[key] = {"tick": tick, "rain": xp.asnumpy(rain),
                            **({"frozen": xp.asnumpy(frozen)} if have_frozen else {}),
                            **{name: xp.asnumpy(array) for name, array in zip(FIELDS, outputs)}}
        return {**dict(zip(FIELDS, outputs)), "freezing_rain_rate": outputs[4]}


#: Where a run keeps its ensemble product frames: ``<run>/<domain>/ensemble/products/ensemble_<valid>.nc``
#: (:mod:`woof.ensemble.batch_product_output`).
PRODUCT_GLOB = "*/ensemble/products/ensemble_*.nc"

#: The IEM ASOS columns the Rust binder reads (rw_ice_verify's asos reader).
ICE_ASOS_DATA = ("tmpf", "wxcodes", "metar", "ice_accretion_1hr")


def run_ice_frames(run: Path) -> dict:
    """``{domain: [frame, ...]}``: the run's ensemble product frames that carry ice products, in time order.

    A frame carries them when the product writer stamped ``ice_accretion_sampling`` on it (it does whenever a
    freezing-rain or ice-accretion field was asked for).  Frames found under the run's dot folders (quarantine)
    and unfinished ``.pending`` files are not frames.
    """
    from woof.netcdf_bridge import open_dataset
    found = {}
    for path in sorted(Path(run).rglob("ensemble_*.nc")):
        relative = path.relative_to(run)
        if (path.parent.name != "products" or path.parent.parent.name != "ensemble"
                or any(part.startswith(".") for part in relative.parts[:-1])):
            continue
        with open_dataset(path) as frame:
            if "ice_accretion_sampling" not in frame.ncattrs():
                continue
            valid = str(frame.getncattr("valid_time"))
        found.setdefault(path.parent.parent.parent.name, []).append((valid, path))
    return {domain: [path for _, path in sorted(rows)] for domain, rows in sorted(found.items())}


def _frame_box(path: Path):
    """(west, south, east, north) of one frame's grid, longitudes in -180..180."""
    from woof.netcdf_bridge import open_dataset
    with open_dataset(path) as frame:
        lat = np.asarray(frame.variables["XLAT"][:], dtype=float)
        lon = np.asarray(frame.variables["XLONG"][:], dtype=float)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())


def _valid(path: Path):
    from datetime import datetime, timezone
    from woof.netcdf_bridge import open_dataset
    with open_dataset(path) as frame:
        text = str(frame.getncattr("valid_time"))
    # The forms rw_ice_verify reads: RFC 3339, WRF's underscore stamp, and the plain ones.
    at = datetime.fromisoformat(text.replace("_", "T", 1) if "_" in text[:11] else text)
    return at.replace(tzinfo=timezone.utc) if at.tzinfo is None else at.astimezone(timezone.utc)


def fetch_ice_asos(frames, cache: Path) -> Path:
    """IEM ASOS reports with weather codes, METAR and hourly ice for the frames' box and span."""
    from datetime import timedelta
    from types import SimpleNamespace
    from woof.obs.surface_networks import networks_for_domain
    from woof.verify.ensemble.obs import fetch_asos
    west, south, east, north = _frame_box(frames[0])
    start, end = _valid(frames[0]) - timedelta(minutes=10), _valid(frames[-1]) + timedelta(minutes=10)
    box = SimpleNamespace(in_box=lambda lat, lon: south <= lat <= north and west <= lon <= east)
    cache.mkdir(parents=True, exist_ok=True)
    return fetch_asos(networks_for_domain(west, south, east, north), box, start, end, cache,
                      data=ICE_ASOS_DATA)[0]


def requests_for_run(run: Path, outdir: Path, *, domain=None, asos_csv=None, mping_json=None,
                     max_distance_km=None, fetch=fetch_ice_asos) -> list:
    """``[(domain, REQUEST.json, its outdir), ...]`` for a run folder: one request per domain with ice frames."""
    import json
    frames = run_ice_frames(run)
    if domain is not None:
        frames = {domain: frames[domain]} if domain in frames else {}
    if not frames:
        raise SystemExit(
            f"woof verify ice: {run} holds no ensemble product frames with ice products"
            + (f" on {domain}" if domain else "")
            + " (<domain>/ensemble/products/ensemble_*.nc stamped ice_accretion_sampling).  They are written by"
            " an ensemble run whose products include freezing_rain_rate, freezing_rain_total or ice_accretion.")
    made = []
    for name, paths in frames.items():
        if len(paths) < 2:
            raise SystemExit(f"woof verify ice: {name} of {run} has {len(paths)} ice product frame; the binding "
                             "needs the start frame and at least one later one")
        where = outdir / name if len(frames) > 1 else outdir
        where.mkdir(parents=True, exist_ok=True)
        request = {"frames": [str(path.resolve()) for path in paths]}
        request["asos_csv"] = str(Path(asos_csv).resolve()) if asos_csv else str(
            Path(fetch(paths, where / "obs")).resolve())
        if mping_json:
            request["mping_json"] = str(Path(mping_json).resolve())
        if max_distance_km is not None:
            request["max_distance_km"] = float(max_distance_km)
        path = where / "request.json"
        path.write_text(json.dumps(request, indent=1) + "\n", encoding="utf-8")
        made.append((name, path, where))
    return made


def main(argv=None):
    """Public observation-binding door; parsing and scoring stay in Rust."""
    import argparse
    import os
    import subprocess
    from woof import bridges
    from woof.rustwx import crate_dir
    parser = argparse.ArgumentParser(prog="woof verify ice",
                                     description="Bind native ice products to ASOS and mPING reports")
    parser.add_argument("command", choices=("verify",))
    parser.add_argument("request", type=Path,
                        help="a run folder (its ensemble product frames with ice products; ASOS reports "
                             "for the domain and the run's span are fetched from IEM unless --asos-csv is given), "
                             "or a REQUEST.json naming frames, asos_csv, mping_json and max_distance_km")
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--domain", default=None, metavar="dNN",
                        help="with a run folder: this domain only (default: every domain with ice frames, "
                             "each in OUTDIR/dNN)")
    parser.add_argument("--asos-csv", type=Path, default=None,
                        help="with a run folder: these IEM ASOS reports instead of fetching them")
    parser.add_argument("--mping-json", type=Path, default=None,
                        help="with a run folder: an mPING export to bind as well")
    parser.add_argument("--max-distance-km", type=float, default=None,
                        help="with a run folder: the nearest grid point within this distance (default 15)")
    args = parser.parse_args(argv)
    name = bridges.executable_name("rw_ice_verify")
    found = None
    if not os.environ.get("WOOF_ICE_VERIFY"):
        found = next((p for p in (crate_dir()/"target"/"release"/name,
                                  crate_dir()/"target"/"debug"/name) if p.is_file()), None)
    found = found or bridges.find_artifact("WOOF_ICE_VERIFY", name)
    if found is None:
        parser.error("rw_ice_verify is missing; observation reports cannot be matched or scored. "
                     "Stage it with woof fetch-bridges, or build tools/rustwx with "
                     "cargo build --release -p rw-obs --bin rw_ice_verify")
    usable, detail = bridges.bridge_abi_matches("rw_ice_verify", found)
    if not usable:
        parser.error(f"{found}: {detail}; this binary cannot bind the native ice contract")
    if not args.request.is_dir():
        return subprocess.run([str(found), str(args.request), str(args.outdir)], check=False).returncode
    status = 0
    for domain, request, where in requests_for_run(
            args.request, args.outdir, domain=args.domain, asos_csv=args.asos_csv,
            mping_json=args.mping_json, max_distance_km=args.max_distance_km):
        print(f"woof verify ice: {domain}: {request}", flush=True)
        status = max(status, subprocess.run([str(found), str(request), str(where)], check=False).returncode)
    return status


if __name__ == "__main__":
    raise SystemExit(main())

"""Fire-danger orchestration. Rust owns weather I/O, indices and persistence.

``woof fire-danger RUN`` (woof/fire_danger.py) is the command for a finished forecast.
Run a native request with ``python -m woof.fire_danger_state run REQUEST.json``.
This door serves Canadian FWI, NFDRS 2016 and KBDI with carried state. ``spinup``
fetches ERA5's weather and its land mask; maps leave open water blank.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

PRODUCTS = ("fwi_ffmc", "fwi_dmc", "fwi_dc", "fwi_isi", "fwi_bui", "fwi_fwi", "kbdi", "nfdrs_mc1", "nfdrs_mc10", "nfdrs_mc100", "nfdrs_mc1000", "nfdrs_live_herb", "nfdrs_live_wood", "nfdrs_gsi", "nfdrs_erc", "nfdrs_bi", "nfdrs_sc")


def binary() -> Path:
    from woof.bridges import fetch_on_demand, on_demand_failure
    found = _find()
    if found is None and not os.environ.get("WOOF_FIRE_INDICES") and fetch_on_demand("rw_fire_indices"):
        # On demand since 2.9.4 (PyPI per-file limit): pinned in this release's
        # bundle, staged by the first fire-danger request that needs it.
        found = _find()
    if found is None:
        failure = on_demand_failure("rw_fire_indices")
        raise FileNotFoundError("Build rw_fire_indices with cargo build --release -p fire-indices in tools/rustwx, or set WOOF_FIRE_INDICES to the binary."
                                + (f" ({failure})" if failure else ""))
    return found


def _find() -> Path | None:
    from woof.bridges import (accept_resolved, default_bridge_dir,
                                legacy_bridge_candidates, packaged_bridge_dir,
                                executable_name)
    root = Path(__file__).resolve().parent.parent
    override = os.environ.get("WOOF_FIRE_INDICES")
    filename = executable_name("rw_fire_indices")
    candidates = (Path(override).expanduser(),) if override else (
        packaged_bridge_dir() / filename,
        default_bridge_dir() / filename,
        *legacy_bridge_candidates(filename),
        root / "libexec/bridges" / filename,
        root / "tools/rustwx/target/release" / filename,
        root / "tools/rustwx/target/debug" / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            resolved = accept_resolved(candidate.resolve())
            result = subprocess.run([str(resolved), "--abi"], capture_output=True, text=True, check=True)
            if result.stdout.strip() != "GPUWM_FIRE_INDICES_V1":
                raise ValueError(f"Fire-danger executable has an incompatible state contract: {resolved}")
            return resolved
    return None


def run(request: Path, *, render: bool = False, land_mask: Path | None = None) -> dict:
    """Run one native request, or complete a finished one; ``render`` draws every day's maps.

    ``land_mask`` names a NetCDF file with a land mask on the forcing's grid. Without it the mask
    comes from the inputs, or from the state a run continues.
    """
    from woof import rustwx
    command = [str(binary()), str(request)]
    if land_mask is not None:
        command += ["--land-mask", str(land_mask)]
    subprocess.run(command, check=True, env=rustwx.renderer_env())
    config = json.loads(request.read_text())
    receipt = json.loads(Path(config["receipt"]).read_text())
    if render:
        draw(receipt, Path(config["output"]))
    return receipt


def draw(receipt: dict, output: Path, *, quiet: bool = False) -> None:
    """One map of every index for every day of ``receipt``, in ``maps`` beside ``output``."""
    from woof import rustwx
    renderer = rustwx.find_renderer()
    if renderer is None:
        raise FileNotFoundError("rw_wrfbatch is required for fire-danger maps")
    for daily in receipt["daily"]:
        for product in receipt["products"]:
            result = rustwx.run_cf_renderer(renderer, output, variable=product, quiet=quiet,
                out_dir=output.parent / "maps", valid=daily["valid"],
                receipt=output.parent / f"render-{product}-{daily['local_date']}.json")
            if result:
                raise RuntimeError(f"Native renderer failed for {product} at {daily['valid']}")


def spinup(config_path: Path) -> dict:
    """Acquire only needed ERA5 fields via the existing generic Rust route.

    ERA5 data are research opt-in under CC-BY-4.0, not a shipping default.
    Configuration names start (first hourly interval after standard noon),
    days, area (S,W,N,E), output root, member, utc_offset_hours, initial_kbdi,
    annual_rain_mm and annual_rain_source. Every acquisition retains a receipt.

    Beside each day's six fields it fetches ERA5's land mask once (one field at one
    hour, about 0.2 MB), so fire maps leave open water blank. The mask is a request of
    its own: forcing kept from an earlier run is used as it is, and only the mask is
    fetched. Without a network the run goes on and its maps colour the water.
    """
    from datetime import datetime, timedelta, timezone
    from woof.era5_arco import ARCO_STORE
    from woof.fetch import ERA5_PRESSURE_LEVELS_HPA
    config = json.loads(config_path.read_text())
    if config.get("research_era5_license") != "CC-BY-4.0":
        raise ValueError("ERA5 spin-up requires research_era5_license=CC-BY-4.0")
    start = datetime.fromisoformat(config["start"].replace("Z", "+00:00"))
    if start.tzinfo is None:
        raise ValueError("ERA5 start requires an explicit UTC timezone")
    start = start.astimezone(timezone.utc)
    local_prior = start - timedelta(hours=1) + timedelta(hours=config["utc_offset_hours"])
    if local_prior.hour != 12 or start.minute or start.second or start.microsecond:
        raise ValueError("ERA5 start must be the hourly interval after local standard noon")
    if type(config["days"]) is not int or config["days"] < 14:
        raise ValueError("ERA5 spin-up needs at least 14 whole days")
    out = Path(config["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fields = (("2m_temperature", "T2", "K"), ("2m_dewpoint_temperature", "D2", "K"),
              ("10m_u_component_of_wind", "U10", "m s-1"),
              ("10m_v_component_of_wind", "V10", "m s-1"),
              ("total_precipitation", "TP", "m"),
              ("surface_solar_radiation_downwards", "SSRD", "J m-2"))

    def request(times, rows):
        return {"store": ARCO_STORE, "times": [t.isoformat().replace("+00:00", "Z") for t in times],
                "area": config["area"], "expected_levels_hpa": list(ERA5_PRESSURE_LEVELS_HPA),
                "fields": [{"source": s, "output": n, "units": u, "pressure": False}
                           for s, n, u in rows]}

    inputs = []
    for day in range(config["days"]):
        target = out / f"forcing-{day:04d}.nc"
        wanted = request([start + timedelta(hours=24 * day + hour) for hour in range(24)], fields)
        request_path = out / f"acquisition-{day:04d}.json"
        if not _kept(wanted, request_path, target):
            if target.exists():
                raise FileExistsError(f"Incomplete prior ERA5 acquisition: {target}")
            _acquire(wanted, request_path, target)
        inputs.append(str(target))
    land_mask = out / "land-mask.nc"
    wanted = request([start], [("land_sea_mask", "land_sea_mask", "1")])
    request_path = out / "acquisition-land-mask.json"
    if not _kept(wanted, request_path, land_mask):
        # Not weather, and small: an incomplete one is fetched again rather than refused.
        land_mask.unlink(missing_ok=True)
        try:
            _acquire(wanted, request_path, land_mask)
        except (OSError, RuntimeError, ValueError) as error:
            reason = (str(error) or type(error).__name__).splitlines()[-1]
            print("fire danger: ERA5's land mask was not fetched; the same spinup command run again "
                  f"fetches only the mask ({reason})", flush=True)
            land_mask = None
    native = {key: config[key] for key in ("member", "utc_offset_hours", "initial_kbdi",
                                           "annual_rain_source")}
    for key in ("annual_rain_mm", "annual_rain_grid", "initial_fwi", "nfdrs", "compute_backend"):
        if key in config:
            native[key] = config[key]
    native.update(inputs=inputs, state_out=str(out / "state.json"),
                  output=str(out / "indices.nc"), receipt=str(out / "receipt.json"))
    request_path = out / "run.json"
    request_path.write_text(json.dumps(native, indent=2) + "\n")
    return run(request_path, land_mask=land_mask)


def _kept(request: dict, request_path: Path, target: Path) -> bool:
    """Whether ``target`` is this exact request's complete download.

    Acquisition can resume only when the native receipt binds this exact request.
    Missing receipts are incomplete downloads, never reusable data.
    """
    result_path = request_path.with_suffix(".result.json")
    hash_path = request_path.with_suffix(".sha256")
    return (hash_path.is_file() and target.is_file() and request_path.is_file() and result_path.is_file()
            and json.loads(request_path.read_text()) == request
            and json.loads(result_path.read_text()).get("schema") == "arwen.regular-forcing.v1"
            and hash_path.read_text().strip() == _sha256(target))


def _acquire(request: dict, request_path: Path, target: Path) -> None:
    from woof.zarr_bridge import extract_regular_zarr
    extract_regular_zarr(request, request_path=request_path, output=target)
    request_path.with_suffix(".sha256").write_text(_sha256(target) + "\n")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("run")
    command.add_argument("request", type=Path)
    command.add_argument("--render", action="store_true", help="draw all seventeen maps of every day")
    command.add_argument("--land-mask", type=Path, metavar="FILE.nc",
                         help="a land mask on the forcing's grid, when neither the inputs nor the state carry one")
    command = sub.add_parser("spinup")
    command.add_argument("request", type=Path)
    for name in ("verify", "verify-nfdrs", "climatology", "compare"):
        command = sub.add_parser(name)
        command.add_argument("request", type=Path)
    args = parser.parse_args()
    if args.command == "spinup":
        spinup(args.request)
    elif args.command in ("verify", "verify-nfdrs", "climatology", "compare"):
        from woof import rustwx
        subprocess.run([str(binary()), args.command, str(args.request)], check=True,
                       env=rustwx.renderer_env())
    else:
        run(args.request, render=args.render, land_mask=args.land_mask)


if __name__ == "__main__":
    main()

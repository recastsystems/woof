"""``woof fire-danger RUN``: fire-danger indices and maps for a finished forecast folder.

Reads the run's own wrfout frames, turns them into hourly weather on a regular grid (``rw_fire_indices forcing``),
works out the seventeen indices at each local noon and draws their maps. The dryness left at the end is kept in
``state.json``, which the next forecast goes on from with ``--state``. docs/public/FIRE-DANGER.md.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

#: Written last, so a folder that holds it is finished.
RECEIPT = "receipt.json"
#: What a stopped run leaves behind: ours, and made again from the frames.
_PARTS = ("forcing.nc", "forcing.json", "annual-rain.nc", "indices.nc", "state.json", "forcing-request.json", "run.json",
          "indices.nc.partial", "forcing.nc.partial")


def _frames(run: Path, domain: int | None) -> tuple[int, list[Path]]:
    """The domain asked for (the finest that stays in place by default) and its history, in time order."""
    from woof.downscale import _FRAME_RE, _parent_history_files, parent_domain_inventory
    if not run.is_dir():
        raise ValueError(f"{run} is not a folder")
    # `woof go` keeps the forecast in RUN/run, beside its prepared start.
    run = next((folder for folder in (run, run / "run", run / "chain" / "run")
                if folder.is_dir() and _parent_history_files(folder)), run)
    files = _parent_history_files(run)
    rows = parent_domain_inventory(run)
    if not rows:
        raise ValueError(f"{run} holds no wrfout files; give a finished forecast's run folder")

    def of(number):
        return [path for path in files if int(_FRAME_RE.match(path.name).group("dom")) == number]

    present = ", ".join(str(row["id"]) for row in rows)
    if domain is not None:
        if domain not in [row["id"] for row in rows]:
            raise ValueError(f"{run} has no domain {domain} (it has {present})")
        return domain, of(domain)
    for row in sorted(rows, key=lambda row: (row["dx_m"] or float("inf"), -row["id"])):
        paths = of(row["id"])
        if _corner(paths[0]) == _corner(paths[-1]):
            return row["id"], paths
    raise ValueError(f"every domain of {run} moves with its storm; fire danger needs one that stays in place")


def _corner(path: Path) -> tuple[float, float]:
    from woof import netcdf_bridge
    with netcdf_bridge.open_dataset(path) as dataset:
        return tuple(round(float(dataset.variables[name][0, 0, 0]), 4) for name in ("XLAT", "XLONG"))


def _native(*command: str) -> str:
    """Run one step of rw_fire_indices; returns what it said, and raises its own sentence where it failed."""
    from woof import rustwx
    from woof.fire_danger_state import binary
    done = subprocess.run([str(binary()), *command], capture_output=True, text=True,
                          env=_with_compiler(rustwx.renderer_env()))
    if done.returncode:
        raise ValueError((done.stderr or done.stdout).strip().splitlines()[-1].removeprefix("fire indices: "))
    return done.stderr


def _with_compiler(env: dict) -> dict:
    """``env`` with the folder of the CUDA compiler library CuPy uses.

    The fuel moisture kernel is compiled as it starts. A pip install keeps the library inside site-packages, where
    a native program's loader does not look, so the step ran on the processor.
    """
    try:
        from cuda.pathfinder import load_nvidia_dynamic_lib
        folder = str(Path(load_nvidia_dynamic_lib("nvrtc").abs_path).parent)
    except (ImportError, RuntimeError, OSError):
        return env
    name = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    return {**env, name: os.pathsep.join(filter(None, (folder, env.get(name))))}


def fire_danger(run: Path, *, domain: int | None = None, out: Path | None = None, state: Path | None = None,
                initial_kbdi: float | None = None, annual_rain_mm: float | None = None, fuel_model: str | None = None,
                spacing_degrees: float | None = None, maps: bool = True, say=print) -> dict:
    """Indices, maps and state for ``run``; returns the native receipt with ``folder`` added."""
    from woof import fire_danger_state
    run = Path(run).resolve()
    domain, frames = _frames(run, domain)
    folder = Path(out).resolve() if out else run / "fire-danger" / f"d{domain:02d}"
    if state is not None:
        state = Path(state).resolve()
        state = state / "state.json" if state.is_dir() else state
        if not state.is_file():
            raise ValueError(f"no fire-danger state at {state}")
        for name, value in (("--initial-kbdi", initial_kbdi), ("--annual-rain-mm", annual_rain_mm),
                            ("--fuel-model", fuel_model), ("--spacing", spacing_degrees)):
            if value is not None:
                raise ValueError(f"{name} is for a new start; the state already holds it")
        if state.parent == folder:
            raise ValueError("--state names this run's own result; give another --out to go on from it")
    asked = {"frames": [str(path) for path in frames], "state": None if state is None else str(state),
             "initial_kbdi": initial_kbdi, "annual_rain_mm": annual_rain_mm, "fuel_model": fuel_model,
             "spacing_degrees": spacing_degrees}
    asked_path, receipt_path = folder / "asked.json", folder / RECEIPT
    if folder.exists() and any(folder.iterdir()):
        if not asked_path.is_file():
            raise ValueError(f"{folder} holds other files; give an empty --out")
        if receipt_path.is_file() and json.loads(asked_path.read_text(encoding="utf-8")) != asked:
            raise ValueError(f"{folder} holds the result of a different request; give another --out")
        if not receipt_path.is_file():
            for name in _PARTS:
                (folder / name).unlink(missing_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    asked_path.write_text(json.dumps(asked, indent=2) + "\n", encoding="utf-8")
    if not receipt_path.is_file():
        request = {"frames": asked["frames"], "output": str(folder / "forcing.nc"),
                   "annual_rain_output": str(folder / "annual-rain.nc"), "receipt": str(folder / "forcing.json")}
        request.update({key: value for key, value in (("state_in", asked["state"]), ("annual_rain_mm", annual_rain_mm),
                                                      ("spacing_degrees", spacing_degrees)) if value is not None})
        path = folder / "forcing-request.json"
        path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        _native("forcing", str(path))
        made = json.loads((folder / "forcing.json").read_text(encoding="utf-8"))
        say(f"fire danger: domain {domain}, {made['frames']} frames from {made['first_frame']} to {made['last_frame']}, "
            f"on {made['nx']} x {made['ny']} points {made['spacing_degrees']:.4g} degrees apart")
        if made["filled_hours"]:
            say(f"fire danger: the {made['filled_hours']} hours between the last local noon and the start take the "
                "forecast's own weather at the same time of day, without rain")
        request = {"inputs": [str(folder / "forcing.nc")], "member": made["member"] or f"d{domain:02d}",
                   "utc_offset_hours": made["utc_offset_hours"], "annual_rain_grid": str(folder / "annual-rain.nc"),
                   "annual_rain_source": made["annual_rain_source"], "output": str(folder / "indices.nc"),
                   "state_out": str(folder / "state.json"), "receipt": str(receipt_path)}
        if state is not None:
            request.update(state_in=str(state), nfdrs=made["nfdrs"])
        else:
            request["initial_kbdi"] = 0.0 if initial_kbdi is None else initial_kbdi
            request["normal_rain_history"] = True
            if fuel_model:
                request["nfdrs"] = {"fuel_model": fuel_model}
            say("fire danger: a new record: "
                + ("the drought values start" if initial_kbdi is None else f"KBDI starts at {initial_kbdi:g}, the others")
                + " at their start-of-season values; --state goes on from an earlier run")
        path = folder / "run.json"
        path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        said = _native(str(path))
        reason = [line for line in said.splitlines() if line.startswith("Nelson uses Rust CPU")]
        if reason:
            say("fire danger: the fuel moisture was worked out on the processor, not the card "
                f"({reason[0].partition(': ')[2] or 'no card'})")
        (folder / "forcing.nc").unlink()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if maps:
        shutil.rmtree(folder / "maps", ignore_errors=True)
        fire_danger_state.draw(receipt, folder / "indices.nc", quiet=True)
    days = [row["local_date"] for row in receipt["daily"]]
    say(f"fire danger: {len(days)} day{'s' if len(days) != 1 else ''} ({', '.join(days)}) in {folder}")
    if maps:
        say(f"fire danger: {len(days) * len(receipt['products'])} maps in {folder / 'maps'}")
    say(f"fire danger: the next forecast goes on with --state {folder / 'state.json'}")
    return {**receipt, "folder": str(folder)}


def main(args) -> int:
    try:
        fire_danger(args.run, domain=args.domain, out=args.out, state=args.state, initial_kbdi=args.initial_kbdi,
                    annual_rain_mm=args.annual_rain_mm, fuel_model=args.fuel_model, spacing_degrees=args.spacing,
                    maps=not args.no_maps, say=lambda line: print(line, flush=True))
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"woof fire-danger: {error}") from error
    return 0


def register_cli(sub) -> None:
    parser = sub.add_parser("fire-danger", help="fire-danger indices and maps for a finished forecast folder",
                            description="Canadian FWI, Keetch-Byram and US NFDRS indices at each local noon of a "
                                        "finished forecast, with a map of each. docs/public/FIRE-DANGER.md")
    parser.add_argument("run", type=Path, metavar="RUN", help="a finished forecast's run folder, or a folder of wrfout files")
    parser.add_argument("--domain", type=int, metavar="N", help="the domain to use (default: the finest that stays in place)")
    parser.add_argument("--out", type=Path, metavar="DIR", help="where to write (default: RUN/fire-danger/dNN)")
    parser.add_argument("--state", type=Path, metavar="STATE.json",
                        help="go on from the state.json (or the folder) of an earlier fire-danger run")
    parser.add_argument("--initial-kbdi", type=float, metavar="0..800",
                        help="Keetch-Byram drought index at the start of a new record (default 0, soaked ground)")
    parser.add_argument("--annual-rain-mm", type=float, metavar="MM",
                        help="mean yearly rain for every point (default: the 1991-2020 normals)")
    parser.add_argument("--fuel-model", choices=("V", "W", "X", "Y", "Z"),
                        help="NFDRS 2016 fuel model: V grass, W grass-shrub, X brush, Y timber (default), Z slash")
    parser.add_argument("--spacing", type=float, metavar="DEGREES", help="distance between points (default: the model's own)")
    parser.add_argument("--no-maps", action="store_true", help="write the indices only")
    parser.set_defaults(func=main)

#!/usr/bin/env python3
"""Command line of WOOF-RDA (rapid data assimilation on GPUs; experimental).

Reached as ``woof rda ...`` (the WOOF door, present only when recast-woof-rda is installed) or as
``woof-rda ...``; the two are the same program.

Subcommands:
  - woof-rda run --engine 4dvar|fast [--background rrfs|hrrr] [--config ...]
  - woof-rda doctor [--engine 4dvar|fast] [--gpu 0] [--mesh-receipt PATH] [--strict] [--json]
  - woof-rda verify-receipt <cycle_receipt.json> [--json]
  - woof-rda build-obs ...
  - woof-rda mesh-receipt ...

Exit codes (a refusal is one line on stderr, with no traceback):
  0 = success
  3 = refused input (invalid args, out-of-CONUS, xtime mismatch, config SHA-256 mismatch, MRMS guard, overlap lock)
  4 = missing required data (mesh receipt, init/obs files, bridges, no covering radar)
  5 = insufficient GPU VRAM
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

warnings.filterwarnings(
    "ignore",
    message=r"The global interpreter lock \(GIL\) has been enabled.*",
    category=RuntimeWarning,
)

from . import __version__
from .config import load_and_validate_config, resolve_config_path
from .doctor import format_doctor_report, run_doctor
from .errors import (
    EXIT_INSUFFICIENT_VRAM,
    EXIT_MISSING_DATA,
    EXIT_OK,
    EXIT_REFUSED_INPUT,
    InsufficientVramError,
    MissingDataError,
    RefusedInputError,
)
from .receipt import verify_cycle_receipt


def _prog() -> str:
    """`woof rda` when the WOOF door started this, else `woof-rda`."""
    return "woof rda" if (sys.argv and sys.argv[0] == "woof rda") else "woof-rda"


class _SingleLineArgumentParser(argparse.ArgumentParser):
    """Refuse invalid CLI arguments cleanly with a single-line RefusedInputError (rc=3)."""

    def error(self, message: str) -> None:
        raise RefusedInputError(f"INVALID ARGUMENT: {message}")


def _parse_iso_utc(s: str) -> dt.datetime:
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).astimezone(dt.timezone.utc)      # without a zone it is UTC, as --help says
    except Exception as exc:
        raise RefusedInputError(f"INVALID UTC TIME '{s}': {exc}") from exc


def _cmd_doctor(argv: Sequence[str]) -> int:
    ap = _SingleLineArgumentParser(prog=f"{_prog()} doctor", description="Check WOOF-RDA installation, config locks, and GPUs")
    ap.add_argument("--engine", choices=("4dvar", "fast"), default=None)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--mesh-receipt", type=Path, default=None,
                    help="size the 4dvar card check from this mesh receipt (cells and levels)")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    rep = run_doctor(engine=args.engine, gpu_id=args.gpu, strict=args.strict, mesh_receipt=args.mesh_receipt)
    print(format_doctor_report(rep, as_json=args.as_json))
    return EXIT_OK if rep["ok"] else EXIT_REFUSED_INPUT


def _cmd_verify_receipt(argv: Sequence[str]) -> int:
    ap = _SingleLineArgumentParser(prog=f"{_prog()} verify-receipt", description="Verify WOOF-RDA cycle_receipt.json invariants")
    ap.add_argument("receipt", type=Path, help="Path to cycle_receipt.json")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    res = verify_cycle_receipt(args.receipt)
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        print(f"OK ({res['engine']}): {res['receipt_path']} [mrms_files_opened_analysis=[], checks_passed=True]")
    return EXIT_OK


def _cmd_run(argv: Sequence[str]) -> int:
    ap = _SingleLineArgumentParser(
        prog=f"{_prog()} run",
        description="Run one WOOF-RDA analysis and forecast cycle (engine 4dvar or fast)",
    )
    ap.add_argument("--engine", choices=("4dvar", "fast"), required=True)
    ap.add_argument("--background", choices=("rrfs", "hrrr"), default=None,
                    help="start and boundary source (4dvar: rrfs by default, or hrrr; fast: hrrr only)")
    ap.add_argument("--config", type=str, default=None, help="Config YAML path, builtin config filename, or measured-spread (experimental: its "
                                                                 "morning or daytime file by the UTC hour of --start)")
    ap.add_argument("--expected-config-sha256", type=str, default=None)
    ap.add_argument("--mesh-receipt", type=Path, default=None)
    ap.add_argument("--obs-dir", type=Path, default=None)
    ap.add_argument("--aux-obs-dir", type=Path, default=None)
    ap.add_argument("--ctrl-dir", type=Path, default=None)
    ap.add_argument("--bg-beg", type=Path, default=None)
    ap.add_argument("--bg-end", type=Path, default=None)
    ap.add_argument("--restart-from", type=Path, default=None)
    ap.add_argument("--checkpoint-hours", type=float, default=None)
    ap.add_argument("--hourly-anchor-nc", type=Path, default=None)
    ap.add_argument("--warm-start", type=str, default=None, help="4dvar engine: 'true' or the previous cycle's directory; fast engine: the previous cycle's directory")
    ap.add_argument("--start", type=str, default=None, help="UTC ISO analysis time T0 (e.g. 2026-12-06T19:00:00Z)")
    ap.add_argument("--center", type=str, default=None, help="Domain center LAT,LON")
    ap.add_argument("--bounds", type=str, default=None, help="Domain bounds W,E,S,N")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index (4dvar engine)")
    ap.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU list (fast engine)")
    ap.add_argument("--max-vram-gib", type=float, default=None,
                    help="GPU memory budget in GiB. The 4dvar engine refuses one too small for the mesh and "
                         "card and names the smallest; it does not hold for two ranks on one card (README, Limits)")
    ap.add_argument("--profile", type=str, default="3km")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--skip-forecast", action="store_true")
    ap.add_argument("--skip-ctrl", action="store_true")
    ap.add_argument("--keep-warm-states", type=int, default=2)
    # fast engine only, forwarded to its cycle driver
    ap.add_argument("--cold-window-min", type=int, default=None)
    ap.add_argument("--public-label", type=str, default=None)
    ap.add_argument("--checkpoint-mode", choices=("warm", "cold", "none"), default=None)
    ap.add_argument("--no-control-maps", action="store_true")
    args, extra = ap.parse_known_args(argv)

    if args.engine == "fast":
        if args.background == "rrfs":
            raise RefusedInputError("UNSUPPORTED --background rrfs FOR --engine fast: the fast engine's recipe "
                                    "starts from HRRR only (pass --background hrrr or leave it out)")
        args.background = "hrrr"
    elif args.background is None:
        args.background = "rrfs"

    cfg_path = resolve_config_path(args.engine, background=args.background, config_arg=args.config,
                                   start=_parse_iso_utc(args.start) if args.start else None)
    cfg, cfg_path, _ = load_and_validate_config(
        args.engine,
        background=args.background,
        config_arg=cfg_path,
        expected_sha256=args.expected_config_sha256,
        verify_lock=True,
    )

    if args.engine == "fast":
        if extra:
            raise RefusedInputError(f"UNKNOWN ARGUMENTS: {' '.join(extra)}")
        for flag_name, flag_val in (
            ("--skip-forecast", args.skip_forecast),
            ("--restart-from", args.restart_from),
            ("--checkpoint-hours", args.checkpoint_hours),
            ("--aux-obs-dir", args.aux_obs_dir),
            ("--ctrl-dir", args.ctrl_dir),
            ("--bg-beg", args.bg_beg),
            ("--bg-end", args.bg_end),
            ("--hourly-anchor-nc", args.hourly_anchor_nc),
        ):
            if flag_val:
                raise RefusedInputError(f"UNSUPPORTED FLAG FOR --engine fast: {flag_name}")
        from .engines.fast import cycle_driver as fast_driver

        fwd: List[str] = ["--config", str(cfg_path), "--profile", args.profile, "--keep-warm-states", str(args.keep_warm_states)]
        if args.start:
            fwd.extend(["--start", args.start])
        if args.center:
            fwd.append(f"--center={args.center}")
        if args.bounds:
            fwd.append(f"--bounds={args.bounds}")
        if args.mesh_receipt:
            fwd.extend(["--mesh-receipt", str(args.mesh_receipt)])
        if args.obs_dir:
            fwd.extend(["--obs-dir", str(args.obs_dir)])
        if args.gpus:
            fwd.extend(["--gpus", args.gpus])
        elif args.gpu is not None:
            fwd.extend(["--gpus", str(args.gpu)])
        if args.max_vram_gib is not None:
            fwd.extend(["--max-vram-gib", str(args.max_vram_gib)])
        if args.out_dir:
            fwd.extend(["--out-dir", str(args.out_dir)])
        if args.warm_start:
            fwd.extend(["--warm-start", args.warm_start])
        if args.skip_ctrl:
            fwd.append("--skip-ctrl")
        if args.cold_window_min is not None:
            fwd.extend(["--cold-window-min", str(args.cold_window_min)])
        if args.public_label is not None:
            fwd.extend(["--public-label", args.public_label])
        if args.checkpoint_mode is not None:
            fwd.extend(["--checkpoint-mode", args.checkpoint_mode])
        if args.no_control_maps:
            fwd.append("--no-control-maps")
        return int(fast_driver.main(fwd))

    # 4dvar engine
    if extra:
        raise RefusedInputError(f"UNKNOWN ARGUMENTS: {' '.join(extra)}")
    for flag_name, flag_val in (("--skip-ctrl", args.skip_ctrl), ("--cold-window-min", args.cold_window_min),
                                ("--public-label", args.public_label), ("--checkpoint-mode", args.checkpoint_mode),
                                ("--no-control-maps", args.no_control_maps)):
        if flag_val:
            raise RefusedInputError(f"UNSUPPORTED FLAG FOR --engine 4dvar: {flag_name}")
    if args.gpus:
        raise RefusedInputError("UNSUPPORTED FLAG FOR --engine 4dvar: use --gpu N (the engine runs on one card)")
    if not args.start:
        raise RefusedInputError("MISSING REQUIRED ARGUMENT: --start (UTC ISO analysis time T0)")
    t0_dt = _parse_iso_utc(args.start)

    # Optional 4-corner CONUS domain check if center/bounds supplied
    if args.center and args.bounds:
        from .engines.fast.cycle_driver import assert_conus_domain_and_radars, parse_bounds_wesn, parse_center_latlon

        clat, clon = parse_center_latlon(args.center)
        bounds = parse_bounds_wesn(args.bounds)
        conus_cfg = {
            "start_analysis": {
                "domain_guard": {
                    "conus_only": True,
                    "lat_bounds_deg": [24.0, 50.0],
                    "lon_bounds_deg": [-126.0, -66.0],
                    "min_covering_radars": 1,
                    "radar_max_range_km": 230.0,
                    "refusal_reason": "Weather radar coverage and regional analysis cover the contiguous United States only.",
                }
            }
        }
        assert_conus_domain_and_radars(clat, clon, bounds, conus_cfg)

    if args.mesh_receipt is None:
        raise MissingDataError("Missing required --mesh-receipt path")
    if args.obs_dir is None:
        raise MissingDataError("Missing required --obs-dir path")
    if args.out_dir is None:
        raise RefusedInputError("MISSING REQUIRED ARGUMENT: --out-dir")

    from .engines.fourdvar.runner import run_full_cycle

    warm_flag = False
    restart_path = args.restart_from
    if args.warm_start is not None:
        ws_low = args.warm_start.strip().lower()
        if ws_low in ("false", "0", "no", "none", ""):
            warm_flag = False
        elif ws_low in ("true", "1", "yes"):
            warm_flag = True
        else:
            ws_dir = Path(args.warm_start)
            if not ws_dir.exists():
                raise MissingDataError(f"Warm-start path not found: {ws_dir}")
            warm_flag = True
            if restart_path is None:
                ckpt_cand = ws_dir / "restart_checkpoint.pkl"
                if ckpt_cand.is_file():
                    restart_path = ckpt_cand

    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        receipt = run_full_cycle(
            background=args.background,
            config_path=cfg_path,
            mesh_receipt_path=args.mesh_receipt,
            obs_win_dir=args.obs_dir,
            aux_obs_root=args.aux_obs_dir,
            ctrl_dir=args.ctrl_dir,
            bg_beg_nc=args.bg_beg,
            bg_end_nc=args.bg_end,
            restart_from=restart_path,
            checkpoint_hours=args.checkpoint_hours,
            hourly_anchor_nc=args.hourly_anchor_nc,
            warm_start=warm_flag,
            t0_dt=t0_dt,
            gpu_id=args.gpu,
            max_vram_gib=args.max_vram_gib,
            out_dir=args.out_dir,
            skip_forecast=args.skip_forecast,
            expected_config_sha256=args.expected_config_sha256,
        )
    except Exception as exc:
        _fourdvar_failed(args.out_dir, t0_dt, " ".join(str(exc).split()) or type(exc).__name__)
        raise
    if not args.skip_forecast:
        _fourdvar_publish(args.out_dir, args.mesh_receipt, args.obs_dir, t0_dt, args.bounds, receipt or {})
    return EXIT_OK


def _count_locations(paths) -> int:
    import netCDF4 as nc

    total = 0
    for p in paths:
        try:
            with nc.Dataset(str(p), "r") as ds:
                total += len(ds.dimensions["Location"]) if "Location" in ds.dimensions else 0
        except (OSError, KeyError):
            continue
    return total


def _fourdvar_obs_counts(obs_dir: Path, t0_dt: dt.datetime, receipt: Optional[dict] = None) -> dict:
    """Observations by kind that a 4dvar cycle at T0 used: the 15-minute radar window (its folder under
    --obs-dir, or --obs-dir itself) and the surface stations its analysis read, as its receipt counts them
    (0 when it read none; before 1.2.7 this counted the stations of build-obs's file, which the analysis
    did not read)."""
    from .engines.fourdvar.runner import resolve_radar_window_dir

    radar = resolve_radar_window_dir(obs_dir, t0_dt, 15)
    stations = int(((receipt or {}).get("surface_stations") or {}).get("stations_used") or 0)
    return {
        "radar_z": _count_locations([radar / "radar_z.nc4"]),
        "radar_vr": _count_locations([radar / "radar_vr.nc4"]),
        "radar_wind_profile_obs": 0,
        "asos": stations,
    }


FOURDVAR_LEADS_MIN = tuple(range(0, 181, 15))


def _fourdvar_publish(out_dir: Path, mesh_receipt: Path, obs_dir: Path, t0_dt: dt.datetime, bounds: Optional[str],
                      receipt: dict) -> None:
    """Maps, manifest, done marker and status of one finished 4dvar cycle (the fast engine's writers and names)."""
    from .engines.fast import cycle_driver as fd

    cycle_id = f"c_{t0_dt:%Y%m%dT%H%MZ}"
    label = fd.DEFAULT_PUBLIC_BRAND
    fast_cfg, _, _ = load_and_validate_config("fast", background="hrrr", verify_lock=True)
    products = list(fast_cfg["site_output"]["products"])
    fc_dir = Path(receipt.get("forecast_dir") or (out_dir / "fc_3h"))
    leads = [m for m in FOURDVAR_LEADS_MIN
             if (fc_dir / f"history.{t0_dt + dt.timedelta(minutes=m):%Y-%m-%d_%H.%M.%S}.nc").is_file()]
    rendered = {"products": [], "observed_vs_forecast_sheets": []}
    if bounds and leads:
        grid_nc = Path(json.loads(mesh_receipt.read_text(encoding="utf-8"))["grid_nc"])
        rendered = fd.render_site_products_parallel(fc_dir, grid_nc, out_dir, t0_dt, bounds, leads, products,
                                                    obs_dir=None, public_label=label, out_subdir="forecast",
                                                    render_observed_sheets=False)
    elif not bounds:
        print("[4dvar] maps not drawn: pass --bounds=W,E,S,N (the map window)", file=sys.stderr, flush=True)
    ready = fd.utc_now_iso()
    manifest = {
        "schema": "rapid-update-forecast-manifest/2",
        "product": label,
        "cycle_id": cycle_id,
        "init_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_ready_utc": ready,
        "bounds_wesn": bounds,
        "products": rendered["products"],
        "control_maps": None,
        "observed_vs_forecast_sheets": [],
    }
    text = json.dumps(manifest, indent=2) + "\n"
    fd.check_site_word_guard(text, "public/manifest.json")
    (out_dir / "public").mkdir(parents=True, exist_ok=True)
    (out_dir / "public" / "manifest.json").write_text(text, encoding="utf-8")
    done = {"cycle_id": cycle_id, "status": "done", "forecast_ready_utc": ready,
            "cycle_wall_s": receipt.get("total_wall_s"), "degraded": bool(receipt.get("degraded", False)),
            "maps": len(rendered["products"]), "notes": list(receipt.get("notes") or [])}
    (out_dir / "done.json").write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    fd.write_status_files(out_dir, cycle_id, t0_dt, "complete", receipt.get("stage_wall_times_s", {}),
                          _fourdvar_obs_counts(obs_dir, t0_dt, receipt), "National hourly analysis", done=True,
                          public_label=label, forecast_ready_utc=ready,
                          measured_cycle_s=receipt.get("total_wall_s"), notes=receipt.get("notes"))


def _fourdvar_failed(out_dir: Path, t0_dt: dt.datetime, reason: str) -> None:
    from .engines.fast import cycle_driver as fd

    try:
        fd.write_status_files(out_dir, f"c_{t0_dt:%Y%m%dT%H%MZ}", t0_dt, "failed", {}, {}, "National hourly analysis",
                              done=False, failure_reason=reason)
    except Exception:  # the failure itself is what the caller reports
        pass


def _cmd_build_obs(argv: Sequence[str]) -> int:
    from .obs import build_cycle_obs

    old_argv = sys.argv
    try:
        sys.argv = [f"{_prog()} build-obs", *argv]
        return int(build_cycle_obs.main())
    finally:
        sys.argv = old_argv


def _cmd_mesh_receipt(argv: Sequence[str]) -> int:
    from .obs import mesh_receipt

    old_argv = sys.argv
    try:
        sys.argv = [f"{_prog()} mesh-receipt", *argv]
        return int(mesh_receipt.main())
    finally:
        sys.argv = old_argv


def _cmd_sharp_acars(argv: Sequence[str]) -> int:
    from .obs import sharp_acars

    return int(sharp_acars.main(list(argv)))


def _cmd_torch_4dvar(argv: Sequence[str]) -> int:
    from .torch_model.cli import main_4dvar

    return int(main_4dvar(argv, prog=f"{_prog()} torch-4dvar"))


def _cmd_torch_maps(argv: Sequence[str]) -> int:
    from .torch_model.cli import main_maps

    return int(main_maps(argv, prog=f"{_prog()} torch-maps"))


def _cmd_torch_frames(argv: Sequence[str]) -> int:
    from .torch_model.cli import main_frames

    return int(main_frames(argv, prog=f"{_prog()} torch-frames"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    try:
        if not args_list or args_list[0] in ("-h", "--help"):
            print(
                f"WOOF-RDA {__version__}: rapid data assimilation on GPUs (experimental)\n"
                f"Usage: {_prog()} <command> [options]\n"
                "Commands:\n"
                "  run             Run one analysis and forecast cycle (--engine 4dvar|fast --background rrfs|hrrr)\n"
                "  doctor          Check recipe SHA-256 locks, dependencies and free GPU memory\n"
                "  verify-receipt  Check a cycle_receipt.json (no MRMS opened, subprocess isolation, hashes)\n"
                "  build-obs       Fetch Level-II radar and ASOS surface observations for one analysis window (no MRMS)\n"
                "  mesh-receipt    Write mesh_receipt.json from a WOOF-HEX-A regional work directory\n"
                "  sharp-acars     Aircraft ascent/descent soundings from the OU SHARP archive into an aux folder (opt-in;\n"
                "                  research and verification, cases older than 48 hours; the site states no terms)\n"
                "  torch-4dvar     4D-Var with a PyTorch forecast model, e.g. WeatherNext 2 (opt-in, experimental;\n"
                "                  needs the torch extra)\n"
                "  torch-frames    ERA5 frames on a PyTorch model's grid from the public ARCO-ERA5 store (torch extra)\n"
                "  torch-maps      Maps of a torch-4dvar run (background, analysis, increment)"
            )
            return EXIT_OK
        if args_list[0] in ("-V", "--version"):
            print(f"recast-woof-rda {__version__}")
            return EXIT_OK

        sub = args_list[0]
        rest = args_list[1:]
        if sub == "doctor":
            return _cmd_doctor(rest)
        if sub == "verify-receipt":
            return _cmd_verify_receipt(rest)
        if sub == "run":
            return _cmd_run(rest)
        if sub == "build-obs":
            return _cmd_build_obs(rest)
        if sub == "mesh-receipt":
            return _cmd_mesh_receipt(rest)
        if sub == "sharp-acars":
            return _cmd_sharp_acars(rest)
        if sub == "torch-4dvar":
            return _cmd_torch_4dvar(rest)
        if sub == "torch-frames":
            return _cmd_torch_frames(rest)
        if sub == "torch-maps":
            return _cmd_torch_maps(rest)
        raise RefusedInputError(
            f"UNKNOWN COMMAND '{sub}': expected one of run, doctor, verify-receipt, build-obs, mesh-receipt, sharp-acars, "
            "torch-4dvar, torch-frames, torch-maps")
    except (RefusedInputError, MissingDataError, InsufficientVramError) as exc:
        print(f"REFUSED (rc={exc.exit_code}): {exc}", file=sys.stderr, flush=True)
        return int(exc.exit_code)
    except SystemExit as exc:
        if exc.code is None:
            return EXIT_OK
        return int(exc.code) if isinstance(exc.code, int) else 1
    except KeyboardInterrupt:
        print("ERROR (rc=130): interrupted", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        reason = " ".join(str(exc).split())[:600] or "no message"
        code = int(getattr(exc, "exit_code", 1))          # 6: the 4D-Var window was unstable at every step
        print(f"ERROR (rc={code}): {type(exc).__name__}: {reason}", file=sys.stderr, flush=True)
        return code


if __name__ == "__main__":
    sys.exit(main())

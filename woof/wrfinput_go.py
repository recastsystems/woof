"""The go front door for stock WRF inputs, using the existing WRF runner.

Preparation, Rust IO, admission, ensembles, checkpointing and the step loop
remain owned by wrfinput_forecast. Reject changed flags that it cannot read.
"""
from pathlib import Path
from contextlib import nullcontext


def _visual_scope(value):
    from woof.verification_visuals import verification_scope
    return nullcontext() if value is None else verification_scope(value)


def validate_controls(args, *, metem=False):
    """Refuse unused controls before input IO or device admission."""
    if getattr(args, "native_shared_gpu", False):
        args.allow_shared_gpu = True
        args.no_supervise = True
        args.native_shared_gpu = False
    from woof.cli import build_parser
    from woof.go_cli import GoRefusal
    defaults = vars(build_parser(go_only=True).parse_args(["go"]))
    consumed = {
        # The CLI uses this private receipt to identify explicitly supplied flags.
        "_supplied_go_options",
        "child_strip", "strip_point", "strip_steps", "strip_start_seconds",
        "command", "func", "ingest_preflight_handler", "interactive", "wrfinput", "outdir", "restart", "allow_shared_gpu",
        "members", "keep_member_files", "render_products", "verify_visuals",
        "history_compression", "no_memory_gate", "explain", "keep_checkpoints",
        "soil_source", "rrtmg_variant", "thompson_version", "restart_from",
        "checkpoint_at", "gpu_uuid", "health_debug", "lake_state", "lake_state_path",
        "no_supervise", "benchmark", "dry_run", "run_stamp", "run_seconds",
        # CLI scopes apply output formats before dispatch.
        "output_config", "output_format", "icechunk_store",
    }
    flag_inputs = getattr(args, "wrfinput", None) is not None
    if flag_inputs and getattr(args, "config", None) is not None:
        raise GoRefusal("--wrfinput reads its producing namelist.input; select exactly one input owner; remove CONFIG")
    if not flag_inputs:
        consumed.add("config")
    if not metem:
        consumed.update(("edge_hold", "edge_advect_minutes"))
        if getattr(args, "tiles", None) in _TILES_MODES:
            consumed.add("tiles")
    if metem:
        consumed.difference_update({"benchmark", "dry_run", "run_stamp", "soil_source",
                                    "rrtmg_variant", "thompson_version", "restart_from",
                                    "checkpoint_at", "gpu_uuid", "health_debug", "keep_checkpoints"})
        consumed.add("explain")
    unused = [({"render_section": "--section"}.get(name, "--" + name.replace("_", "-"))) for name, value in vars(args).items()
              if name not in consumed and value != defaults.get(name)]
    if unused:
        raise GoRefusal("WRF inputs do not consume " + ", ".join(sorted(unused))
                        + "; launching would ignore the requested setting")


def _dry_run(run, directory, outdir, *, run_seconds=None, restart=None, lake_state=None):
    import json
    from woof.wrfinput_forecast import lake_plan_lines, refuse_incomplete_wrfinput, wrfinput_window_seconds
    if restart is None:
        refuse_incomplete_wrfinput(run)
    seconds = (run.experiment.run_seconds if run_seconds is None
               else wrfinput_window_seconds(run, run_seconds))
    # What each domain's lakes will start from, as the run's plan review
    # prints it: a plain dry run named no lake source, although the default
    # asks GLSEA on a domain with Great Lakes cells.  Not read when
    # --lake-state chose forcing or a row, which "lake_state" below says.
    lake_plan = lake_plan_lines(run, restart=restart) if lake_state in (None, "auto") else []
    print(json.dumps({"route": "native-wrf", "input": str(directory),
                      "outdir": str(outdir), "grid_ids": list(run.grid_ids),
                      "run_seconds": seconds,
                      # Present only when --lake-state chose one.
                      **({} if getattr(run, "lake_state_note", None) is None
                         else {"lake_state": run.lake_state_note}),
                      **({"lake_state_plan": lake_plan} if lake_plan else {}),
                      **({"edge_advect_minutes": run.edge_advect_minutes}
                         if getattr(run, "edge_advect_minutes", None) is not None else {}),
                      **({"edge_hold_km": run.edge_hold}
                         if getattr(run, "edge_hold", None) is not None else {}),
                      "namelist_input": str(run.namelist_input)}, indent=2))
    return 0


#: ``--tiles`` modes this route writes; ``off`` names what it does unasked.
_TILES_MODES = ("on", "auto")


def _resolve_inputs(directory, args):
    from woof.wrfinput_door import resolve_wrfinput_run
    return resolve_wrfinput_run(directory, **_tiles(args), **{
        name: getattr(args, name) for name in (
            "rrtmg_variant", "thompson_version", "restart_from",
            "lake_state", "lake_state_path", "edge_hold", "edge_advect_minutes")
        if getattr(args, name, None) is not None})


def _tiles(args):
    mode = getattr(args, "tiles", None)
    return {"tiles": mode} if mode in _TILES_MODES else {}


def _launch_flag_inputs(args):
    validate_controls(args)
    from woof.ensemble.door import request_for_inputs
    request = request_for_inputs(members=getattr(args, "members", None),
                                keep_member_files=getattr(args, "keep_member_files", None))
    from woof.core.resident_admission import memory_gate_override
    from woof.wrfinput_forecast import run_wrf_forecast
    directory = Path(args.wrfinput)
    outdir = args.outdir or directory.parent / (directory.name + "-go")
    from woof import run_stamp
    resolved = _resolve_inputs(directory, args)
    outdir = run_stamp.resolve(outdir, init=resolved.experiment.start_time,
                              enabled=args.run_stamp == "on", create=False)
    if args.dry_run:
        return _dry_run(resolved, directory, outdir, run_seconds=getattr(args, "run_seconds", None),
                        restart=getattr(args, "restart", None),
                        lake_state=getattr(args, "lake_state", None))
    from woof.go_cli import _checkpoint_retention
    with memory_gate_override(args.no_memory_gate), _visual_scope(args.verify_visuals), _checkpoint_retention(
            args.keep_checkpoints, named=getattr(args, "checkpoint_at", None)):
        return run_wrf_forecast(directory, outdir, restart=args.restart,
            allow_shared_gpu=args.allow_shared_gpu,
            exclusive_gpu=not args.no_supervise,
            benchmark=args.benchmark,
            **{key: getattr(args, key) for key in _GO_INPUT_CONTROLS
               if key not in {"run_seconds", "benchmark", "allow_shared_gpu"}
               and getattr(args, key, None) is not None
               and getattr(args, key) is not False},
            **({"run_seconds": args.run_seconds} if getattr(args, "run_seconds", None) is not None else {}),
            **_tiles(args),
            render_products=args.render_products,
            **({"ensemble_request": request.receipt()} if request is not None else {}))


def launch(args, *, observer=None):
    from woof.go_cli import GoRefusal
    from woof.core.resident_admission import memory_gate_override
    from woof.wrfinput_forecast import run_wrf_forecast
    from woof.ensemble.door import request_for_inputs
    from woof import run_stamp

    if observer is not None:
        raise GoRefusal("The WRF-input forecast reports native progress; this "
                        "launch observer cannot account for its stages")
    if getattr(args, "wrfinput", None) is not None:
        return _launch_flag_inputs(args)
    validate_controls(args)
    request = request_for_inputs(
        members=getattr(args, "members", None),
        keep_member_files=getattr(args, "keep_member_files", None))
    directory = Path(args.config)
    run = _resolve_inputs(directory, args)
    root = args.outdir or directory.with_name(directory.name + "-go")
    outdir = run_stamp.resolve(root, init=run.experiment.start_time,
                              enabled=args.run_stamp == "on", create=False)
    if args.dry_run:
        return _dry_run(run, directory, outdir, run_seconds=getattr(args, "run_seconds", None),
                        restart=getattr(args, "restart", None),
                        lake_state=getattr(args, "lake_state", None))
    from woof.go_cli import _checkpoint_retention
    with (memory_gate_override(args.no_memory_gate),
          _visual_scope(args.verify_visuals),
          _checkpoint_retention(args.keep_checkpoints, named=getattr(args, "checkpoint_at", None))):
        return run_wrf_forecast(
            directory, outdir, restart=args.restart,
            render_products=args.render_products,
            exclusive_gpu=not args.no_supervise,
            benchmark=getattr(args, "benchmark", False),
            **{key: getattr(args, key) for key in _GO_INPUT_CONTROLS
               if key not in {"run_seconds", "benchmark", "allow_shared_gpu"}
               and getattr(args, key, None) is not None
               and getattr(args, key) is not False},
            **({"run_seconds": args.run_seconds} if getattr(args, "run_seconds", None) is not None else {}),
            **_tiles(args),
            allow_shared_gpu=getattr(args, "allow_shared_gpu", False),
            **({} if request is None else {"ensemble_request": request.receipt()}))


def add_go_input_arguments(parser):
    """Register only native controls absent from the composed GO parser."""
    def add(flag, *args, **kwargs):
        if flag not in parser._option_string_actions:
            parser.add_argument(flag, *args, **kwargs)
    add('--wrfinput', type=Path, metavar='DIR',
                        help='start from real.exe wrfinput_d0*, wrfbdy_d01 and namelist.input instead of CONFIG')
    add('--no-supervise', action='store_true',
                        help='WRF inputs: integrate in this process under an existing device reservation')
    add('--run-seconds', type=float, default=None,
                        help='WRF inputs: shorten the forecast within its forcing coverage')
    add('--soil-source', type=Path, default=None,
                        help='WRF inputs: original met_em and Vtable directory for soil recovery')
    add('--rrtmg-variant', choices=('rrtmg_legacy', 'rte-rrtmgp'), default=None,
                        help='WRF inputs: preserve legacy RRTMG unless explicitly overridden')
    add('--thompson-version', choices=('wrf_461', 'wrf_44'), default=None,
        help="WRF inputs: classic Thompson generation; default: the one the files' producer TITLE names")
    add('--restart-from', type=Path, default=None, metavar='WRFRST',
                        help='WRF inputs: start from native WRF restart state')
    add('--checkpoint-at', default=None, metavar='TIMES',
                        help='WRF inputs: scheduled checkpoint times, or end')
    add('--benchmark', action='store_true',
                        help='WRF inputs: record forecast timing without rendering or post-run verification')
    add('--gpu-uuid', default=None,
                        help='WRF inputs: select the supervised worker GPU')
    add('--allow-shared-gpu', action='store_true',
                        help='WRF inputs: allow the existing priced shared-GPU admission')
    add('--health-debug', action='store_true',
                        help='WRF inputs: write detailed health diagnostics')
    from woof.ingest.lake_state import add_lake_state_arguments
    from woof.wrfinput_door import add_edge_advection_argument, add_edge_hold_argument
    add_edge_hold_argument(parser)
    add_edge_advection_argument(parser)
    add_lake_state_arguments(parser, prefix='WRF and met_em inputs: ')


_GO_INPUT_CONTROLS = (
    'run_seconds', 'soil_source', 'rrtmg_variant', 'thompson_version',
    'restart_from', 'checkpoint_at', 'benchmark', 'gpu_uuid',
    'allow_shared_gpu', 'health_debug', 'lake_state', 'lake_state_path', 'edge_hold', 'edge_advect_minutes',
)


#: Input controls the CONFIG route also carries (woof.go_cli._at_flag_lake_state
#: writes them into every [[domain]]), so they are not refused there.
_CONFIG_ROUTED_CONTROLS = ('lake_state', 'lake_state_path', 'edge_hold')


def refuse_unrouted_go_controls(args):
    """A WRF-only control must not disappear on go's CONFIG route."""
    unused = ['--' + key.replace('_', '-') for key in _GO_INPUT_CONTROLS
              if key not in _CONFIG_ROUTED_CONTROLS
              and getattr(args, key, None) is not None
              and getattr(args, key) is not False]
    if unused:
        raise ValueError(', '.join(unused) + ' controls WRF-input execution; '
                         'this CONFIG route would not consume it. Add --wrfinput DIR or remove the control')



def run_wrf_go(args):
    """Compatibility name for the composed native-input owner."""
    return launch(args)

"""``woof adjoint-test`` and ``woof sensitivity``: the derivative doors, from the command line.

``woof adjoint-test --kernels`` runs the woof.ad self-test (G1 to G4, the
checkpoint check and the refusals) on two of woof's own kernels, on states
shipped with the package: about 35 s and 1.1 GB of card memory on an RTX 5090.
``--strict`` captures fresh states from a 48 x 48 x 40 forecast run now and
checks a 6-call window with 1, 3 and 6 checkpoint slots: the release-cut size.
``--reach`` (experimental, opt-in) runs the derivative and transpose checks
again on one offered kernel of each physics family that woof.ad's generator
reaches among woof's own kernels (woof.ad.reach; docs/ad.md, "Reach").
``--physics-options`` (experimental, opt-in) runs them on the kernels of the
opt-in physics options pbl3d_opt, cloud_shadow_3d and p3_wet_ice_refl
(woof.ad.physics_options; docs/physics-options.md).
Every shipped derivative kernel names the card architectures its checks ran on
("proven_on" in MANIFEST.json and REACH.json); the command prints this card's
architecture and, for a kernel not measured on it, one line saying so: this
run is then that card's check.
``woof adjoint-test CASE`` runs the gates of the regional adjoint (one physics
suite; docs/adjoint.md) on a built-in case; ``--wrfinput DIR`` (experimental,
opt-in) runs them, and ``woof sensitivity``, on a real domain from a WRF-style
real-data start folder.
It and ``woof sensitivity`` run on any card architecture, with one log line
when the regional adjoint's kernels were not measured on it ("proven_on" in
woof/ad/regional/PROVEN.json).
All run on woof's default arithmetic; GPUWM_WRF_EXACT=1 is refused.
"""
from __future__ import annotations

import json
from pathlib import Path


def _case_names() -> str:
    from woof.ad.regional.cases import CASES
    return ", ".join(CASES)


def register_cli(subparsers):
    p = subparsers.add_parser(
        "adjoint-test",
        help="check tangent-linear and adjoint kernels, or the regional adjoint, against the released engine",
        description=__doc__.split("\n\n")[1] if "\n\n" in __doc__ else None)
    p.add_argument("case", nargs="?", default=None,
                   help=f"a built-in case of the regional adjoint ({_case_names()}): run its gates")
    p.add_argument("--kernels", action="store_true",
                   help="run the woof.ad self-test on woof's own coriolis and diffusion kernels")
    p.add_argument("--strict", action="store_true",
                   help="capture states from a forecast now (48x48x40, 30 steps) and check a 6-call "
                        "window with 1, 3 and 6 checkpoint slots (the release-cut gate)")
    p.add_argument("--reach", action="store_true",
                   help="experimental: check one offered kernel of each physics family the generator "
                        "reaches among woof's own kernels (woof.ad.reach)")
    p.add_argument("--physics-options", action="store_true",
                   help="experimental: check the derivatives of the opt-in physics options pbl3d_opt, "
                        "cloud_shadow_3d and p3_wet_ice_refl (woof.ad.physics_options)")
    p.add_argument("--grid", type=int, default=None, help="forecast grid points per side for --strict (default 48)")
    p.add_argument("--allow-unproven-arch", action="store_true",
                   help="accepted and changes nothing since 3.0.11: kernels whose checks were measured on other "
                        "card architectures run on this one with one log line naming the measured ones, and "
                        "this command is that card's check")
    p.add_argument("--steps", default="1", help="regional: window lengths in steps, comma-separated (default 1)")
    p.add_argument("--directions", default="white-all,white-dyn,smooth-dyn,fields",
                   help="regional: finite-difference directions, comma-separated: white-all, white-dyn, smooth-dyn, "
                        "white-qv, white-hyd, white-land, field:<name>, per-field (see docs/adjoint.md)")
    p.add_argument("--reference-python", default=None, metavar="PYTHON",
                   help="regional: also compare with this interpreter's woof (for example a venv holding the "
                        "released wheel); finite differences then come from it")
    p.add_argument("--no-kernel-g2", action="store_true", help="regional: skip the per-kernel dot tests")
    p.add_argument("--workdir", type=Path, default=None, help="regional: keep the gate files here")
    p.add_argument("--json", type=Path, default=None, metavar="FILE", help="write the full receipt here")
    _wrfinput_arguments(p)
    _precision_argument(p, "f64, which the checks are measured against")
    _regularisation_arguments(p, 0.0)
    _gfs_v17_arguments(p)
    p.set_defaults(func=adjoint_test_main)

    s = subparsers.add_parser(
        "sensitivity",
        help="gradient of a measure of the end state with respect to the start (regional adjoint)",
        description="The gradient of J = the mean of a measure (rain, 2 m temperature, 10 m wind, gust, radar "
                    "reflectivity, or a model field) over an area at the end of a window, with respect to every "
                    "prognostic field at the start, on a built-in case of the regional adjoint or, with "
                    "--wrfinput DIR, on a real domain; with the price before it runs, how far the gradient holds "
                    "after, and maps with --maps.")
    s.add_argument("case", nargs="?", default=None, help=f"a built-in case ({_case_names()})")
    s.add_argument("--steps", type=int, default=None, help="window length in steps (or --minutes)")
    s.add_argument("--minutes", type=float, default=None, help="window length in minutes (or --steps)")
    s.add_argument("--measure", required=True, metavar="NAME[:ranges]",
                   help="what J averages at the window's end: rain (on the ground during the window, mm), t2, q2, "
                        "u10, v10, wind10, gust, refl (largest radar reflectivity of the column, dBZ), with "
                        "NAME:j0-j1,i0-i1 for a box of rows and columns; or a prognostic field (thp, qv, u ...), "
                        "with FIELD:k0-k1,j0-j1,i0-i1 (inclusive index ranges)")
    s.add_argument("--at", default=None, metavar="LAT,LON",
                   help="average the measure within --radius-km of this point instead of index ranges (a real "
                        "domain)")
    s.add_argument("--radius-km", type=float, default=25.0, help="with --at: the radius, km (default 25)")
    s.add_argument("--box", default=None, metavar="SOUTH,NORTH,WEST,EAST",
                   help="average the measure over this latitude and longitude box instead (a real domain)")
    s.add_argument("--maps", type=Path, default=None, metavar="DIR",
                   help="draw maps into DIR (a real domain): for each of 1 K warmer, 1 g/kg moister and 1 m/s more "
                        "wind along the rows and the columns in the lowest 3 km over a 27 km square, the change of "
                        "the measure; and the measured quantity at the window's end; with sensitivity.nc beside them")
    s.add_argument("--slots", type=int, default=None,
                   help="store this many model states and recompute the rest (checkpoint schedule)")
    s.add_argument("--held", default=None, metavar="SWITCH[,SWITCH]",
                   help="hold these switches in the derivative (pbl_top, cloud_top_mixing, limiters, microphysics, "
                        "radiation; docs/adjoint.md 'Held switches'), or exact for none (the default)")
    s.add_argument("--check", choices=("on", "off"), default="on",
                   help="on (default): run the window again from the start moved along the gradient, both ways "
                        "(four plain forecasts of the window), and print how far the gradient predicts the "
                        "forecast's change; off skips it")
    s.add_argument("--checkpoints", choices=("card", "host"), default="card",
                   help="where --slots keeps its stored states (default card)")
    s.add_argument("--held-radiation", choices=("allow", "refuse"), default="allow",
                   help="for scripts written before gpuwm 3.1: every window runs (allow); refuse stops and says so")
    s.add_argument("--out", type=Path, default=Path("sensitivity.npz"), help="output file (.npz)")
    _wrfinput_arguments(s)
    s.add_argument("--allow-unproven-arch", action="store_true",
                   help="accepted and changes nothing since 3.0.11 (except for a kernel whose own check failed "
                        "on this architecture, which it runs anyway): an architecture the derivative kernels "
                        "were not measured on runs with one log line; woof adjoint-test CASE is its check")
    _precision_argument(s, "auto")
    _regularisation_arguments(s, None)
    s.add_argument("--suite", default=None, metavar="SUITE",
                   help="gfs_v17 (experimental): the gradient of a GFS v17 forecast window, which runs in woof hex: "
                        "the command and every word after 'sensitivity' go to 'woof hex sensitivity' (its own "
                        "options: --metric, --steps, --row and the rest; woof hex sensitivity --help), and its exit "
                        "status is this command's. Needs woof hex installed beside woof")
    les = s.add_argument_group(
        "large-eddy stabilisers (les-* cases; experimental, each makes the gradient approximate, all off by "
        "default; docs/adjoint.md)")
    les.add_argument("--sgs-k", choices=("exact", "held"), default="exact",
                     help="held: the diffusion operators hold the eddy viscosity at its forward value")
    les.add_argument("--eddy-viscosity", default="exact", metavar="SCALE",
                     help="multiply the diffusion operators' eddy viscosity by SCALE (>= 1)")
    les.add_argument("--filter6", default="exact", metavar="SCALE",
                     help="multiply the 6th-order filter's coefficient by SCALE (>= 1)")
    les.add_argument("--lowpass", default="exact", metavar="GAMMA",
                     help="after each step, a spectral low-pass exp(-GAMMA (k/k_nyquist)^4) on the cotangents "
                          "(periodic domains)")
    les.add_argument("--damping", default="exact", metavar="TAU_S",
                     help="after each step, multiply the cotangents by exp(-dt / TAU_S)")
    s.set_defaults(func=sensitivity_main)
    return p


def _precision_argument(p, default: str):
    from woof.ad.regional.precision import CHOICES
    p.add_argument("--ad-grad-prec", choices=CHOICES, default=None,
                   help="regional: the arithmetic of the derivative: f32 (single: a third of the time and two thirds "
                        "of the card memory on a card that is slow in double), f64 (double), or auto: f32 on a card "
                        "whose double rate is 1/16 of its single rate or less, f64 elsewhere. Default: "
                        f"WOOF_AD_GRAD_PREC, then {default}. The forecast is the same bytes in each "
                        "(docs/adjoint.md, 'Single-precision derivative')")


def _regularisation_arguments(p, trace_ice):
    """``trace_ice``: the default of ``--trace-ice``; None is 1e-6 with Thompson (``options.sensitivity_default``)."""
    g = p.add_argument_group(
        "experimental derivative-only options (regional; the forecast is untouched)")
    g.add_argument("--diff6-limiter-width", type=float, default=0.0, metavar="W",
                   help="smooth the 6th-order filter's limiter in the derivative with width W (0, the default, "
                        "is the exact derivative; docs/adjoint.md)")
    g.add_argument("--cloud-fraction", choices=("live", "held"), default="live",
                   help="live (default): radiation's cloud fraction is differentiated; held: an approximation "
                        "that omits the sensitivity of radiation to cloud fraction")
    word = ("0, the default, is the exact derivative" if trace_ice is not None else
            "the default is 1e-6 with Thompson; 0 is the exact derivative")
    g.add_argument("--trace-ice", type=float, default=trace_ice, metavar="Q",
                   help="where a cell holds less than Q kg/kg of cloud ice, take Thompson's derivative to it at Q "
                        f"({word}, which can grow without bound over long moist windows; 1e-6 is the amount checked; "
                        "docs/adjoint.md)")


def _gfs_v17_arguments(p):
    g = p.add_argument_group(
        "the GFS v17 physics step (suite gfs_v17; experimental, opt-in)")
    g.add_argument("--suite", default=None, metavar="SUITE",
                   help="gfs_v17: the twins of the GFS v17 physics step (woof.ad.gfs_v17). Prints which slots of the "
                        "step have a tangent-linear and adjoint and which schemes still lack one; with --columns, runs "
                        "every existing twin's gates on real columns. Exit 0 when the whole step has a derivative and "
                        "its gates pass, 1 when a twin's gate fails or a gate record is missing, 2 on a refusal, 5 when "
                        "every gated twin passes and pieces are still refused by name (slots with no twin, or pieces "
                        "outside the physics group that --columns does not gate)")
    g.add_argument("--columns", default=None, metavar="POOL",
                   help="with --suite gfs_v17: a reference-harness pool (00_pool_before_get_prs_fv3.nc, CCPP "
                        "standard names) to run the twins' gates on: tangent-linear against centred finite "
                        "differences of the real slot for every input and output, switch columns named, the dot test")


def hex_sensitivity_command() -> list[str] | None:
    """The command that runs ``woof hex``, or None when woof hex is not installed beside this woof."""
    import importlib.util
    import shutil
    import sys
    exe = shutil.which("woof hex")
    if exe:
        return [exe]
    try:
        found = importlib.util.find_spec("woof.hex.cli") is not None
    except (ImportError, ValueError):
        found = False
    if found:
        return [sys.executable, "-c", "import sys; from woof.hex.cli import entry; sys.exit(entry())"]
    return None


def sensitivity_suite_main(tokens: list[str]) -> int:
    """``woof sensitivity --suite gfs_v17 ...``: the GFS v17 window's gradient, which woof hex computes.

    THE BREAKAGE THIS PREVENTS (3.0.19): the option was listed in the help, asked for --steps and --measure, and
    every path then ended in a refusal ("this door offers no gfs_v17 gradient"). The gradient of a GFS v17
    forecast window exists in woof hex's own sensitivity command, so the request goes there whole.
    """
    import subprocess
    rest = list(tokens[1:])
    suite = None
    for i, token in enumerate(rest):
        if token == "--suite" and i + 1 < len(rest):
            suite = rest[i + 1]
        elif token.startswith("--suite="):
            suite = token.split("=", 1)[1]
    if suite != "gfs_v17":
        print(f"woof sensitivity: --suite {suite!r}: gfs_v17 is the one suite this command takes (the regional "
              "adjoint takes a case name or --wrfinput DIR)")
        return 2
    command = hex_sensitivity_command()
    shown = " ".join(["woof hex", "sensitivity", *rest])
    if command is None:
        print("woof sensitivity --suite gfs_v17: the gradient of a GFS v17 forecast window is computed by woof hex, "
              "which is not installed beside this woof. Install woof hex (pip install recast-woof) and run: " + shown)
        return 2
    print(f"woof sensitivity: the GFS v17 window's gradient runs in woof hex: {shown}", flush=True)
    return subprocess.call([*command, "sensitivity", *rest])


def _gfs_v17_door(args, door: str) -> int:
    """``--suite gfs_v17``: the step's derivative exactly as far as the twins exist; the rest refused by name."""
    import os
    from woof.ad.gfs_v17 import step as S
    if args.suite != "gfs_v17":
        print(f"woof {door}: --suite {args.suite!r}: only gfs_v17 is a suite this door takes (the regional "
              "adjoint takes a case name)")
        return 2
    from woof.core import noahmp_gfs
    try:
        noahmp_gfs.derivative_options()
    except ValueError as refusal:     # another Noah-MP option set (or a malformed one) in this process
        print(f"woof {door}: {refusal}")
        return 2
    cov = S.coverage()
    print(f"woof {door}: gfs_v17 step: twins for {len(cov['have'])} of {len(cov['have']) + len(cov['missing'])} "
          f"pieces: {', '.join(cov['have']) or 'none'}")
    whole = ("the gfs_v17 step has no whole-step derivative yet; refused by name (never skipped, never identity): "
             + S.refusal_text(cov)) if cov["missing"] else None
    if door != "adjoint-test" or not getattr(args, "columns", None):
        if whole:
            print(f"woof {door}: {whole}")
            return 2
        if door == "adjoint-test":
            print(f"woof {door}: every piece of the gfs_v17 step has a twin; give --columns POOL for the gates")
        else:
            # THE BREAKAGE THIS PREVENTS: this door told the user to give --columns, which its parser refuses.
            print(f"woof {door}: every piece of the gfs_v17 step has a twin, but this door offers no gfs_v17 "
                  "gradient (the gfs_v17 derivative is column checks only); run the twins' gates with: "
                  "woof adjoint-test --suite gfs_v17 --columns POOL")
        return 2
    from woof.ad.gfs_v17.columns import dump, expected_records, not_gated, run_columns, verdict
    rep = run_columns(os.fspath(args.columns),
                      radiation_data=os.environ.get("WOOF_GFS_RADIATION_DATA"),
                      log=lambda line: print(f"woof {door}: {line}"))
    expected = expected_records()
    rep["fails"] = verdict(rep, expected=expected)
    rep["not_gated"] = not_gated(expected)
    if args.json is not None:
        dump(rep, os.fspath(args.json))
    if rep["fails"]:
        print(f"woof {door}: FAIL: " + "; ".join(rep["fails"]))
        return 1
    gated = (f"{len(expected['rows'])} slot gates (phases one and two) and the composed step's dot test")
    tail = ("; NOT GATED by --columns, refused by name (never counted as passed): "
            + ", ".join(f"{s} ({why})" for s, why in rep["not_gated"].items())) if rep["not_gated"] else ""
    if whole:
        print(f"woof {door}: every existing twin PASSES on {rep['columns']} columns ({gated}){tail}; {whole}")
        return 5
    if tail:
        print(f"woof {door}: every gated twin PASSES on {rep['columns']} columns ({gated}){tail}")
        return 5
    print(f"woof {door}: PASS on {rep['columns']} columns ({gated})")
    return 0


def _wrfinput_arguments(p):
    g = p.add_argument_group(
        "a real domain (regional; experimental, opt-in; give this instead of a built-in case)")
    g.add_argument("--wrfinput", type=Path, default=None, metavar="DIR",
                   help="a WRF real-data start folder (wrfinput_d01, wrfbdy_d01, namelist.input), as woof run "
                        "--wrfinput takes; read with RTE+RRTMGP radiation (--rrtmg-variant rte-rrtmgp), the only "
                        "radiation the adjoint differentiates. One domain, a cold start and the supported suite; "
                        "anything else is refused by name before the card is used")
    g.add_argument("--spinup", type=int, default=None, metavar="STEPS",
                   help="with --wrfinput: engine steps run from the folder's start before the window (default 0; "
                        "nothing is recorded over them)")


def _real_case(args, door: str):
    """(case name, exit code): the built-in case, or the real domain --wrfinput names, checked on the CPU."""
    wrf = getattr(args, "wrfinput", None)
    spinup = getattr(args, "spinup", None)
    if wrf is None:
        if spinup is not None:
            print(f"woof {door}: --spinup applies to --wrfinput only (a built-in case has its own spin-up)")
            return None, 2
        return args.case, None
    if args.case is not None:
        print(f"woof {door}: give a built-in case or --wrfinput DIR, not both")
        return None, 2
    if spinup is not None and spinup < 0:
        print(f"woof {door}: --spinup must be 0 or more steps")
        return None, 2
    from woof.ad.regional.cases import real_case
    from woof.ad.regional.door import check_wrfinput
    try:
        dom = check_wrfinput(wrf)
    except (ValueError, OSError) as refusal:     # RefusedOption and the WRF-input door's refusals
        print(f"woof {door}: {refusal}")
        return None, 2
    print(f"woof {door}: real domain {dom['nx']} x {dom['ny']} x {dom['nz']}, dx {dom['dx']:g} m, "
          f"dt {dom['dt']:g} s, from {dom['folder']} (start {dom['start']}); window after {spinup or 0} "
          "engine step(s)")
    return real_case(wrf, spinup or 0), None


def _regularisation(args, door: str):
    from woof.ad.regional.options import Regularisation
    try:
        return Regularisation(diff6_limiter_width=args.diff6_limiter_width, cloud_fraction=args.cloud_fraction,
                              trace_ice=args.trace_ice or 0.0)
    except ValueError as exc:
        print(f"woof {door}: {exc}")
        return None


def _precision_word(args, door: str) -> bool:
    """Whether the derivative's arithmetic asked for (--ad-grad-prec, else WOOF_AD_GRAD_PREC) is one; says so if not."""
    from woof.ad.regional import precision
    try:
        precision.resolve(getattr(args, "ad_grad_prec", None), rate=1)       # the card is not asked here
    except ValueError as exc:
        print(f"woof {door}: {exc}")
        return False
    return True


def _refuse_exact(door: str) -> int | None:
    from woof.ad.kernels import RefusedKernel, refuse_wrf_exact
    try:
        refuse_wrf_exact()
    except RefusedKernel as refusal:
        print(f"woof {door}: {refusal}")
        return 2
    return None


def adjoint_test_main(args) -> int:
    if getattr(args, "suite", None) is not None:
        return _gfs_v17_door(args, "adjoint-test")
    if args.case is not None or getattr(args, "wrfinput", None) is not None:
        return _regional_test(args)
    if getattr(args, "spinup", None) is not None:
        print("woof adjoint-test: --spinup applies to --wrfinput only")
        return 2
    if not args.kernels:
        print("woof adjoint-test: pass --kernels for the woof.ad self-test, or a case name for the "
              "regional adjoint's gates (for example: woof adjoint-test storm32 --steps 1,6).")
        return 2
    refused = _refuse_exact("adjoint-test")
    if refused is not None:
        return refused
    if getattr(args, "ad_grad_prec", None) is not None:
        print("woof adjoint-test: --ad-grad-prec belongs to a regional case, not the kernel self-test")
        return 2
    if args.diff6_limiter_width != 0.0 or args.cloud_fraction != "live" or args.trace_ice != 0.0:
        print("woof adjoint-test: --diff6-limiter-width, --cloud-fraction and --trace-ice belong to a regional case, "
              "not the kernel self-test")
        return 2
    # The usage refusals come before the card is asked for its architecture: a wrong
    # command line is answered the same way on a host with no card.
    if args.reach and (args.strict or args.grid is not None):
        print("woof adjoint-test: --reach runs on its own; leave out --strict and --grid")
        return 2
    if args.physics_options and (args.reach or args.strict or args.grid is not None):
        print("woof adjoint-test: --physics-options runs on its own; leave out --reach, --strict and --grid")
        return 2
    if args.grid is not None and not args.strict:
        print("woof adjoint-test: --grid applies to --strict only")
        return 2
    from woof.ad.kernels import RefusedKernel, card_arch
    allow = bool(getattr(args, "allow_unproven_arch", False))
    print(f"woof adjoint-test: card architecture {card_arch()}"
          + (" (--allow-unproven-arch: accepted, no longer needed)" if allow else ""))
    if args.reach:
        from woof.ad import reach
        try:
            receipt = reach.run_selftest(allow_unproven_arch=allow)
        except RefusedKernel as refusal:
            print(f"woof adjoint-test: REFUSED {refusal}")
            return 2
        for line in reach.summary_lines(receipt):
            print(line)
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(receipt, indent=1, default=float) + "\n", encoding="utf-8")
            print(f"receipt: {args.json}")
        return 0 if receipt["passed"] else 1
    if args.physics_options:
        from woof.ad import physics_options
        receipt = physics_options.run(allow_unproven_arch=allow)
        for line in physics_options.summary_lines(receipt):
            print(line)
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(receipt, indent=1, default=float) + "\n", encoding="utf-8")
            print(f"receipt: {args.json}")
        return 0 if receipt["passed"] else 1
    from woof.ad import selftest
    try:
        if args.strict:
            receipt = selftest.run(states="run", grid=args.grid or 48, forecast_steps=30, window_steps=6,
                                   slots=(1, 3), allow_unproven_arch=allow)
        else:
            receipt = selftest.run(states="shipped", window_steps=4, slots=(1, 2), allow_unproven_arch=allow)
    except RefusedKernel as refusal:
        print(f"woof adjoint-test: REFUSED {refusal}")
        return 2
    for line in selftest.summary_lines(receipt):
        print(line)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(receipt, indent=1, default=float) + "\n", encoding="utf-8")
        print(f"receipt: {args.json}")
    return 0 if receipt["passed"] else 1


def _regional_test(args) -> int:
    if args.kernels or args.strict or args.grid is not None:
        print("woof adjoint-test: --kernels, --strict and --grid belong to the kernel self-test, not a case")
        return 2
    if args.reach or args.physics_options:
        print("woof adjoint-test: --reach and --physics-options belong to the kernel self-test, not a case")
        return 2
    refused = _refuse_exact("adjoint-test")
    if refused is not None:
        return refused
    from woof.ad.regional.cases import CASES
    if args.case is not None and args.case not in CASES:
        print(f"woof adjoint-test: no built-in case {args.case!r} (cases: {', '.join(CASES)})")
        return 2
    case, rc = _real_case(args, "adjoint-test")
    if rc is not None:
        return rc
    reg = _regularisation(args, "adjoint-test")
    if reg is None or not _precision_word(args, "adjoint-test"):
        return 2
    from woof.ad.kernels import RefusedKernel, card_arch
    from woof.ad.regional import gates, session
    from woof.ad.regional.recorder import RefusedKernel as RefusedRegional
    from woof.ad.regional.suite import RefusedOption
    allow = bool(getattr(args, "allow_unproven_arch", False))
    try:
        arch = card_arch()
    except Exception as exc:                                    # noqa: BLE001 -- no card, no driver
        print(f"woof adjoint-test: the regional adjoint runs on a CUDA card, and this host has none ({exc})")
        return 2
    print(f"woof adjoint-test: card architecture {arch}"
          + (" (--allow-unproven-arch: accepted, no longer needed)" if allow else ""))
    try:
        session.attach(allow_unproven_arch=allow)
    except RefusedKernel as refusal:
        print(f"woof adjoint-test: REFUSED {refusal}")
        return 2
    try:
        steps = [int(x) for x in str(args.steps).split(",") if x.strip()]
        directions = tuple(d for d in args.directions.split(",") if d)
        try:
            for d in gates.expand_directions(directions):
                gates.direction_spec(d)
        except KeyError as exc:
            print(f"woof adjoint-test: {exc.args[0]}")
            return 2
        receipt = gates.adjoint_test(case, steps, directions=directions,
                                     reference_python=args.reference_python,
                                     kernel_g2=not args.no_kernel_g2, workdir=args.workdir,
                                     regularisation=reg, allow_unproven_arch=allow,
                                     precision=getattr(args, "ad_grad_prec", None))
    except RefusedKernel as refusal:
        print(f"woof adjoint-test: REFUSED {refusal}")
        return 2
    except (RefusedOption, RefusedRegional, FileNotFoundError) as refusal:
        print(f"woof adjoint-test: {refusal}")
        return 2
    for line in gates.summary_lines(receipt):
        print(line)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(receipt, indent=1, default=_json_default) + "\n", encoding="utf-8")
        print(f"receipt: {args.json}")
    return 0 if receipt["passed"] else 1


def sensitivity_main(args) -> int:
    if getattr(args, "suite", None) is not None:
        return _gfs_v17_door(args, "sensitivity")
    refused = _refuse_exact("sensitivity")
    if refused is not None:
        return refused
    from woof.ad.regional.cases import CASES
    if args.case is None and getattr(args, "wrfinput", None) is None:
        print(f"woof sensitivity: give a built-in case ({', '.join(CASES)}) or --wrfinput DIR")
        return 2
    if args.case is not None and args.case not in CASES:
        print(f"woof sensitivity: no built-in case {args.case!r} (cases: {', '.join(CASES)})")
        return 2
    case, rc = _real_case(args, "sensitivity")
    if rc is not None:
        return rc
    reg = _regularisation(args, "sensitivity")
    if reg is None or not _precision_word(args, "sensitivity"):
        return 2
    from woof.ad.kernels import RefusedKernel
    from woof.ad.regional import door
    from woof.ad.regional.recorder import RefusedKernel as RefusedRegional
    from woof.ad.regional.suite import RefusedOption
    try:
        held = (None if args.held is None
                else tuple(h.strip() for h in args.held.split(",") if h.strip() and h.strip() != "exact"))
        stab = {"sgs_k": args.sgs_k}
        for opt in ("eddy_viscosity", "filter6", "lowpass", "damping"):
            v = getattr(args, opt)
            stab[opt] = v if v == "exact" else float(v)
        if (args.steps is None) == (args.minutes is None):
            raise ValueError("give the window as --steps N or --minutes M (one of them)")
        if getattr(args, "held_radiation", "allow") != "allow":
            raise ValueError("--held-radiation refuse: a window that calls radiation and then holds its heating runs like any "
                             "other (docs/adjoint.md, 'Held radiation'); leave the option out")
        at = None if args.at is None else tuple(float(x) for x in args.at.split(","))
        box = None if args.box is None else tuple(float(x) for x in args.box.split(","))
        if (at is not None and len(at) != 2) or (box is not None and len(box) != 4):
            raise ValueError("--at is LAT,LON and --box is SOUTH,NORTH,WEST,EAST, in degrees")
        if at is not None and box is not None:
            raise ValueError("give --at or --box, not both")
        result = door.sensitivity(case, args.steps, args.measure, slots=args.slots, regularisation=reg,
                                  default_trace_ice=args.trace_ice is None,
                                  minutes=args.minutes, at=at, radius_km=args.radius_km, box=box,
                                  maps=args.maps is not None,
                                  held=held, checkpoints=args.checkpoints,
                                  allow_unproven_arch=bool(getattr(args, "allow_unproven_arch", False)),
                                  precision=getattr(args, "ad_grad_prec", None),
                                  check=getattr(args, "check", "on") == "on", **stab)
    except RefusedKernel as refusal:
        print(f"woof sensitivity: REFUSED {refusal}")
        return 2
    except (RefusedOption, RefusedRegional, ValueError, FileNotFoundError) as refusal:
        print(f"woof sensitivity: {refusal}")
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    door.write(result, args.out)
    m = result["meta"]
    minutes = f", {m['minutes']:g} min," if m.get("minutes") is not None else ""
    print(f"J = {m['J']:.6g} ({m.get('measure_words', m['measure'])} after {m['steps']} steps{minutes} of "
          f"{m['case']}); "
          f"gradients of {len(result['gradients'])} fields written to {args.out} ({m['seconds']:.0f} s)"
          + ("; derivative in single precision" if m.get("precision") == "f32" else ""))
    if m.get("trust"):
        print(f"how far it holds: {m['trust']['line']}")
    if args.maps is not None:
        drawn, why = door.draw_maps(result, args.maps)
        print(f"maps: {len(drawn)} drawn in {args.maps}" + (f" ({why})" if why else ""))
    return 0


def _json_default(o):
    if callable(o):
        return getattr(o, "__name__", repr(o))
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)

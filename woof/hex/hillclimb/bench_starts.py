# SPDX-License-Identifier: Apache-2.0
"""The start track: which analysis a hill-climb case starts from, and how it is cycled (experimental, off by default).

A recipe's ``start`` block (:mod:`.recipe`) names it::

    {"source": "gfs" | "ifs" | "ifs-gfs-top" | <any init-source row with a gfs_v17 global start>,
     "cycling": "cold" | "cold+correction" | "warm-cycled" | "warm-recentred",
     "recentre_every_h": null | 12 | 24, "correction": null | {"engine": ..., ...}, "edits": null | [...]}

Nothing here runs unless a recipe's start differs from the default (GFS's analysis, cold): the bench runner calls
:func:`prepare_start` only then, and passes the init it returns into the case's own forecast command.

THE MODES, each made of doors that already exist, nothing re-implemented:

cold
    The case's start is ``woof hex global --row global-60km --cycle C ... --source X --stage init`` itself
    (:func:`woof.hex.hillclimb.bench_run.prepare_case` with ``--source X``): the init the global door writes is the
    init the forecast reads.  Two runs of that command write files equal in every byte but the MPAS ``file_id``
    global attribute (ten random letters MPAS writes into every file; measured 2026-12-18 on c-2025010600: 9 bytes
    at offsets 2446-2454 of 1,742,647,112), so "the same start" means equal outside ``file_id``.
cold+correction
    The cold start fitted to observations made BEFORE t0 (:mod:`.bench_correction`, WOOF-RDA's global 4D-Var
    driver; observations [t0 - window, t0 - 1 s], the train stations of its station-disjoint split only).
warm-cycled
    Hex cycles itself through the case's block (``cases.v1.json`` ``blocks``: 12-hourly cycles from the block's
    first): every cycle's start is the centre's analysis at that time with the ATMOSPHERE replaced by Hex's own
    12 h forecast from the previous cycle's start (:func:`compose_warm`), corrected when the recipe has a
    correction.  The block's first cycle starts cold.  What a warm start carries is :data:`WARM_TRANSPLANT`; land,
    sea surface, sea ice, snow and ozone come from the centre's analysis at the same time through the gfs_v17
    start's surface donor (the history stream publishes no Noah-MP, liquid-soil or canopy state, so a land-warm
    start would need the forecast checkpoint route), and the boundary-layer TKE starts at zero as in every gfs_v17
    start.
warm-recentred
    Partial cycling: as warm-cycled, except that the 12 h forecast leaving a recentring time (every
    ``recentre_every_h`` hours from the block's first cycle) starts from the centre's analysis at that time instead of
    from Hex's own start.  With 12 every background is a 12 h Hex forecast from the centre's previous analysis; with
    24 the 00 UTC starts carry 24 h of Hex.  The recentre door (:mod:`woof.hex.recentre`) re-centres an ensemble,
    ``a + (x_i - mean)``; one deterministic member is its own mean, so the door would return the analysis itself.

THE NO-FUTURE RULE, by construction and checked (:func:`check_no_future`): a start at t0 reads nothing valid after
t0.  Cold: the centre's analysis at t0.  Correction: observations strictly before t0.  Warm: Hex's own forecasts
that started before t0, the centre's analyses at or before t0, and observations before each cycle's time.  Every
input a start reads is named in its receipt with its valid time, and the receipt is refused if any is later than t0.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
import hashlib
import importlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from .bench_common import BenchError, canonical_json, cycle_datetime, load_cases, sha256_file, write_json
from ..netcdf_lock import NETCDF

SCHEMA = "gpuwm-hex.hillclimb-start/v1"
BLOCK_SCHEMA = "gpuwm-hex.hillclimb-start-block/v1"
#: The start block's defaults: the bench's frozen start (kept equal to :data:`woof.hex.hillclimb.recipe.START_DEFAULTS`).
START_DEFAULTS: dict[str, Any] = {"source": "gfs", "cycling": "cold", "recentre_every_h": None, "correction": None,
                                  "edits": None}
WARM = ("warm-cycled", "warm-recentred")
CYCLINGS = ("cold", "cold+correction", *WARM)
CYCLE_HOURS = 12
SUITE = "gfs_v17"
#: What the forecast reads beside an init: the init door's receipt (the gfs_v17 start finds the analysis files it
#: builds the surface from through it), the init's provenance and the soil remap record.
SIDECARS = ("init-source-receipt.json", "init.nc.provenance.json", "init.nc.soil-remap.json",
            "init.nc.two-metre.npz")
#: The atmosphere a warm start carries: (init variable, history variable of the gfs_v17 cuda-history stream).
WARM_TRANSPLANT: tuple[tuple[str, str], ...] = (
    ("u", "normal_u"), ("w", "w"), ("theta", "theta"), ("rho", "rho"), ("qv", "qv"),
    ("qc", "qc"), ("qr", "qr"), ("qi", "qi"), ("qs", "qs"), ("qg", "qg"), ("ni", "ni"), ("nr", "nr"),
    ("surface_pressure", "surface_pressure"), ("t2m", "t2"), ("q2", "q2"), ("u10", "u10"), ("v10", "v10"),
)
#: What a warm start keeps from the centre's analysis at the same time, and why (written into every warm receipt).
WARM_KEPT: dict[str, str] = {
    "nc": "cloud droplet number: the history stream does not publish it, so the analysis-time value stays",
    "tke": "the gfs_v17 start sets the boundary-layer TKE to zero in every start",
    "land, sea surface, sea ice, snow, ozone": "the gfs_v17 start builds them from the centre's analysis at this "
                                               "time (its surface donor); the history stream carries no Noah-MP, "
                                               "liquid-soil or canopy state",
    "relhum, rh2, precipw": "diagnostics the model recomputes at its first step",
}
#: Correction engines: engine name -> the module whose ``correct_start`` makes the corrected start.
CORRECTION_ENGINES: dict[str, str] = {"woof-rda-global-4dvar": "woof.hex.hillclimb.bench_correction"}
#: The state-edit module of the edit track (``apply_edits``), first one found.
EDIT_MODULES = ("woof.hex.hillclimb.edit_apply", "woof.hex.hillclimb.edit")
CHAIN_FORECAST_EST_S = 420
#: Two longitudes are the same point when they differ by less than this on the circle (float32 rounding at 2 pi is
#: 2.4e-7 rad; 1e-5 rad is 64 m on the equator, far inside a 60 km cell).
LON_TOLERANCE_RAD = 1e-5


# ------------------------------------------------------------------------------------------------------- the recipe

def normalise_start(start: Mapping[str, Any] | None) -> dict[str, Any]:
    """The start block with every key present (defaults filled), checked for the words this module acts on."""

    s = dict(START_DEFAULTS)
    s.update({k: v for k, v in dict(start or {}).items()})
    unknown = sorted(set(s) - set(START_DEFAULTS))
    if unknown:
        raise BenchError(f"start: unknown keys {unknown} (known: {sorted(START_DEFAULTS)})")
    if s["cycling"] not in CYCLINGS:
        raise BenchError(f"start.cycling={s['cycling']!r}: one of {list(CYCLINGS)}")
    if s["cycling"] == "warm-recentred" and s["recentre_every_h"] not in (12, 24):
        raise BenchError("start.cycling 'warm-recentred' needs recentre_every_h 12 or 24")
    if s["cycling"] != "warm-recentred" and s["recentre_every_h"] is not None:
        raise BenchError("start.recentre_every_h is a word of cycling 'warm-recentred' only")
    if s["cycling"] == "cold+correction" and not s["correction"]:
        raise BenchError("start.cycling 'cold+correction' needs a correction")
    if s["correction"] is not None:
        engine = (s["correction"] or {}).get("engine")
        if engine not in CORRECTION_ENGINES:
            raise BenchError(f"start.correction.engine={engine!r}: one of {sorted(CORRECTION_ENGINES)}")
    if s["edits"] == []:
        s["edits"] = None
    return s


def start_key(start: Mapping[str, Any] | None) -> str:
    """``default`` for the bench's own start, else ``s-`` and 16 hex digits of the start's canonical text (keys at
    their default left out), so every recipe with the same start shares one built start."""

    s = normalise_start(start)
    changed = {k: v for k, v in s.items() if v != START_DEFAULTS[k]}
    if not changed:
        return "default"
    return "s-" + hashlib.sha256(canonical_json(changed).encode("utf-8")).hexdigest()[:16]


def _base_key(s: Mapping[str, Any]) -> str:
    """The key of the start without its edits (edits are applied last, on top of it)."""

    return start_key({**s, "edits": None})


# ----------------------------------------------------------------------------------------------- the no-future rule

def _iso(when: _dt.datetime) -> str:
    return when.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(text: str) -> _dt.datetime:
    text = str(text).strip().replace("_", "T")
    if text.endswith("Z"):
        text = text[:-1]
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H"):
        try:
            return _dt.datetime.strptime(text, fmt).replace(tzinfo=_dt.timezone.utc)
        except ValueError:
            continue
    raise BenchError(f"not a time: {text!r}")


def _walk_inputs(node: Any, path: str = "$") -> Iterator[tuple[str, Mapping[str, Any]]]:
    if isinstance(node, Mapping):
        if "valid" in node or "obs_window" in node:
            yield path, node
        for k, v in node.items():
            yield from _walk_inputs(v, f"{path}.{k}")
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from _walk_inputs(v, f"{path}[{i}]")


def check_no_future(receipt: Mapping[str, Any], t0: _dt.datetime) -> int:
    """Refuse a start receipt that names any input valid after ``t0`` (an analysis, a forecast frame or a template
    later than t0) or an observation window that reaches t0.  Returns the number of inputs checked.

    THE BREAKAGE THIS PREVENTS: a start built from information the forecaster could not have had at t0 scores the
    future, not the model or its start."""

    n = 0
    for where, item in _walk_inputs(receipt):
        if "valid" in item:
            if _parse(item["valid"]) > t0:
                raise BenchError(f"start input at {where} ({item.get('what', '?')}) is valid at {item['valid']}, "
                                 f"after the start {_iso(t0)}: no future data")
            n += 1
        if "obs_window" in item:
            lo, hi = item["obs_window"]
            if _parse(hi) >= t0:
                raise BenchError(f"start input at {where} ({item.get('what', '?')}) reads observations to {hi}, "
                                 f"not before the start {_iso(t0)}: only observations before t0")
            n += 1
    return n


# --------------------------------------------------------------------------------------------------------- files

@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _copy_sidecars(src_init: Path, dst_dir: Path) -> list[str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SIDECARS:
        src = src_init.parent / name.replace("init.nc", src_init.name)
        if src.is_file():
            shutil.copyfile(src, dst_dir / name)
            copied.append(name)
    if "init-source-receipt.json" not in copied:
        raise BenchError(f"{src_init.parent} holds no init-source-receipt.json: the gfs_v17 start reads the analysis "
                         "files it builds the surface from through it")
    return copied


def _cycle_text(when: _dt.datetime) -> str:
    return when.strftime("%Y-%m-%dT%H")


def _cycle_id(when: _dt.datetime) -> str:
    return "c-" + when.strftime("%Y%m%d%H")


# -------------------------------------------------------------------------------------------------------- cold

def _case_cycles(table: Mapping[str, Any]) -> set[str]:
    cyc = {c["cycle"] for c in table.get("cases", [])}
    for block in table.get("blocks", []) or []:
        cyc.update(c["cycle"] for c in block.get("cases", []))
    return cyc


def cold_start(when: _dt.datetime, source: str, root: Path, *, log: Callable = print) -> dict[str, Any]:
    """The global door's own start for ``source`` at ``when`` (built once): {"init", "init_sha256", "forecast_argv",
    "grid", "receipt"}.  A frozen case's cycle is built under ROOT/cases (the bench's own case folder, so a GFS start
    is the frozen case's init itself); any other cycle of a block under ROOT/starts/_cold."""

    from .bench_run import prepare_case

    table = load_cases()
    cycle = _cycle_text(when)
    base = root if cycle in _case_cycles(table) else root / "starts" / "_cold"
    extra = None if source == table.get("source", "gfs") else ["--source", source]
    # one build per (cycle, source) across this bench's processes: prepare_case rebuilds a folder it finds unfinished
    with _locked(root / "starts" / "_locks" / f"{when.strftime('%Y%m%d%H')}-{source}.lock"):
        meta = prepare_case({"id": _cycle_id(when), "cycle": cycle}, base, extra_global=extra, log=log)
    receipt = {"what": "cold start", "source": source, "valid": _iso(when), "init": meta["init"],
               "init_sha256": meta["init_sha256"], "init_content_sha256": meta.get("init_content_sha256"),
               "door": ["woof hex", "global", "--row", table["row"], "--cycle", cycle, *(extra or []),
                        "--stage", "init"],
               "identity": "the global door's own init file; equal to any other run of the same command in every "
                           "byte but the MPAS file_id global attribute"}
    return {**meta, "receipt": receipt}


def ensure_decoded(init: Path) -> dict[str, Any] | None:
    """Put back the decoded intermediate (the WPS MET file) the init door wrote beside a start, when it was removed.

    THE BREAKAGE THIS PREVENTS (measured 2026-12-18, c-2024122712 IFS): the bench's frozen case keeps init.nc and the
    products but removes MET:*, and the gfs_v17 start of any source but GFS reads the MET file, so the forecast stopped
    with "No such file or directory: .../MET:2024-12-27_12".  The file is made again by the decode command the init
    door recorded (its receipt's ``decode.argv``, the same met_intermediate build: the writer's sha256 is checked),
    and kept only when its sha256 equals the recorded one."""

    import subprocess

    receipt_path = Path(init).with_name("init-source-receipt.json")
    if not receipt_path.is_file():
        return None
    dec = json.loads(receipt_path.read_text()).get("decode") or {}
    met = dec.get("met")
    if not met or Path(met).is_file() or not dec.get("argv"):
        return None
    met = Path(met)
    with _locked(met.with_name(".decode.lock")):
        if met.is_file():
            return None
        argv = [str(a) for a in dec["argv"]]
        writer = Path(argv[0])
        if not writer.is_file() or sha256_file(writer) != dec.get("writer_sha256"):
            from .. import engines
            local = engines.gpuwm_program(writer.name)
            if local is None or sha256_file(local) != dec.get("writer_sha256"):
                raise BenchError(f"{met} was removed and this machine has no {writer.name} of sha256 "
                                 f"{dec.get('writer_sha256')} to make it again")
            argv[0] = str(local)
        part = met.with_name(met.name + ".part")
        argv[argv.index("--out") + 1] = str(part)
        t0 = time.time()
        r = subprocess.run(argv, capture_output=True, text=True)
        if r.returncode != 0 or not part.is_file():
            raise BenchError(f"remaking {met.name} failed ({r.returncode}): {r.stderr[-400:]}")
        got = sha256_file(part)
        if got != dec.get("met_sha256"):
            part.unlink()
            raise BenchError(f"remade {met.name} has sha256 {got}, the init door recorded {dec.get('met_sha256')}")
        part.replace(met)
    return {"what": "decoded intermediate remade", "path": str(met), "sha256": got,
            "seconds": round(time.time() - t0, 1)}


# -------------------------------------------------------------------------------------------------- correction

def correct(init: Path, when: _dt.datetime, out_dir: Path, correction: Mapping[str, Any], *,
            log: Callable = print) -> dict[str, Any]:
    """The correction engine's start at ``when`` from ``init`` (cached in ``out_dir``): {"init", "receipt"}."""

    done = out_dir / "correction-receipt.json"
    if done.is_file() and (out_dir / "init.nc").is_file():
        receipt = json.loads(done.read_text())
        if receipt.get("sha256_out") == sha256_file(out_dir / "init.nc"):
            return {"init": out_dir / "init.nc", "receipt": receipt}
    engine = correction.get("engine")
    module_name = CORRECTION_ENGINES.get(engine)
    if module_name is None:
        raise BenchError(f"correction engine {engine!r} is not one of {sorted(CORRECTION_ENGINES)}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise BenchError(f"correction engine {engine!r}: {module_name} is not in this build ({exc})") from exc
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    t0 = time.time()
    receipt = dict(module.correct_start(Path(init).parent, when, out_dir, dict(correction)))
    receipt.setdefault("seconds", round(time.time() - t0, 1))
    receipt["what"] = f"correction ({engine})"
    receipt["valid"] = _iso(when)
    receipt["sha256_out"] = sha256_file(out_dir / "init.nc")
    check_no_future(receipt, when)
    write_json(done, receipt)
    log(f"correction at {_iso(when)}: {receipt['seconds']} s")
    return {"init": out_dir / "init.nc", "receipt": receipt}


# --------------------------------------------------------------------------------------------------------- warm

def _xtime(ds: Any) -> str:
    raw = np.asarray(ds.variables["xtime"][0])
    text = raw.tobytes().decode("utf-8", "replace") if raw.dtype.kind in ("S", "U") else bytes(raw).decode()
    return text.replace("\x00", "").strip()


def compose_warm(template_init: Path, frame: Path, when: _dt.datetime, out_dir: Path) -> dict[str, Any]:
    """A warm start at ``when``: the template (the centre's analysis at ``when``, the global door's init) with the
    atmosphere of :data:`WARM_TRANSPLANT` replaced by Hex's own history frame valid at ``when``.  Writes
    ``out_dir/init.nc`` and its sidecars; returns the receipt.  Refused, with the template untouched, when the frame
    is not valid at ``when``, is from another mesh or cell order, or carries a non-finite value."""

    from netCDF4 import Dataset

    stamp = when.strftime("%Y-%m-%d_%H:%M:%S")
    with NETCDF, Dataset(str(frame)) as h, Dataset(str(template_init)) as t:
        h.set_auto_maskandscale(False)
        t.set_auto_maskandscale(False)
        hx, tx = _xtime(h), _xtime(t)
        if hx[:19] != stamp:
            raise BenchError(f"warm start at {stamp}: the history frame {frame} is valid at {hx!r}")
        if tx[:19] != stamp:
            raise BenchError(f"warm start at {stamp}: the template {template_init} is valid at {tx!r}")
        for name in ("indexToCellID", "indexToEdgeID"):
            if not np.array_equal(np.asarray(h.variables[name][:]), np.asarray(t.variables[name][:])):
                raise BenchError(f"warm start: {name} differs between {frame} and {template_init} (another mesh or "
                                 "cell order: a transplant would read another column's state)")
        for name in ("latCell", "latEdge"):
            a = np.asarray(h.variables[name][:]).astype(np.float32)
            b = np.asarray(t.variables[name][:]).astype(np.float32)
            if not np.array_equal(a, b):
                raise BenchError(f"warm start: {name} differs between {frame} and {template_init}")
        # The history stream writes longitude in [-pi, pi] and the init in [0, 2 pi] (measured on the gfs_v17
        # 60 km route, 2025-02-10T12): the same points, compared on the circle to float32 rounding.
        for name in ("lonCell", "lonEdge"):
            a = np.asarray(h.variables[name][:], np.float64)
            b = np.asarray(t.variables[name][:], np.float64)
            gap = np.abs(np.angle(np.exp(1j * (a - b))))
            if not np.all(gap < LON_TOLERANCE_RAD):
                raise BenchError(f"warm start: {name} differs between {frame} and {template_init} "
                                 f"(largest {float(gap.max()):.3g} rad)")
        payload: dict[str, np.ndarray] = {}
        for init_name, hist_name in WARM_TRANSPLANT:
            if init_name not in t.variables:
                continue
            if hist_name not in h.variables:
                raise BenchError(f"warm start: the history frame {frame} does not publish {hist_name!r} "
                                 f"(the start's {init_name})")
            src = np.asarray(h.variables[hist_name][:])
            if tuple(src.shape) != tuple(t.variables[init_name].shape):
                raise BenchError(f"warm start: {hist_name} {src.shape} does not fit {init_name} "
                                 f"{t.variables[init_name].shape}")
            if not np.all(np.isfinite(src)):
                raise BenchError(f"warm start: {hist_name} in {frame} has non-finite values")
            payload[init_name] = src
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecars = _copy_sidecars(template_init, out_dir)
    target = out_dir / "init.nc"
    part = out_dir / "init.nc.part"
    shutil.copyfile(template_init, part)
    stats = {}
    with NETCDF, Dataset(str(part), "a") as t:
        t.set_auto_maskandscale(False)
        for name, src in payload.items():
            var = t.variables[name]
            before = np.asarray(var[:], dtype=np.float64)
            var[...] = src.astype(var.dtype, copy=False)
            d = src.astype(np.float64) - before
            stats[name] = {"rms_change": float(np.sqrt(np.mean(d * d))), "max_abs_change": float(np.max(np.abs(d)))}
        t.setncattr("gpuwm_hex_hillclimb_warm_start", f"atmosphere from {frame.name} valid {stamp}")
    part.replace(target)
    return {"what": "warm start", "valid": _iso(when), "init": str(target), "sha256_out": sha256_file(target),
            "template": {"what": "centre analysis (template)", "path": str(template_init), "valid": _iso(when),
                         "sha256": sha256_file(template_init)},
            "frame": {"what": "Hex history frame", "path": str(frame), "valid": _iso(when),
                      "sha256": sha256_file(frame)},
            "carried": [{"field": a, "from": b} for a, b in WARM_TRANSPLANT if a in payload],
            "kept_from_template": WARM_KEPT, "change_vs_template": stats, "sidecars": sidecars}


def _block_for(case: Mapping[str, Any], table: Mapping[str, Any]) -> dict[str, Any]:
    for block in table.get("blocks", []) or []:
        if case.get("block") == block["id"] or any(c["id"] == case.get("id") for c in block.get("cases", [])):
            return block
    raise BenchError(f"{case.get('id')}: the warm start modes are scored on a block's cases only "
                     f"(cases.v1.json blocks: {[b['id'] for b in table.get('blocks', []) or []]})")


def _call_forecast(run_forecast: Callable, argv: list[str], env: dict, cdir: Path, name: str) -> dict:
    try:
        return run_forecast(argv, env, cdir, name, CHAIN_FORECAST_EST_S)
    except TypeError:
        return run_forecast(argv, env)


def prepare_block(block_cycles: Sequence[str], start: Mapping[str, Any], root: Path,
                  run_forecast: Callable | None = None, *, scored: Sequence[str] | None = None,
                  log: Callable = print) -> dict[str, Any]:
    """Cycle a warm mode through a block and return {"starts": {cycle: {"init", "receipt"}}, "receipt"} for the
    scored cycles (default: the block's cases in cases.v1.json).  Only the chain the scored starts need is run:
    every 12 h Hex forecast goes through ``run_forecast(argv, env, cdir, name, est_s)`` (the bench runner's card
    pool); each piece is kept under ROOT/starts/<key>/_block-<first cycle>/ and never built twice."""

    s = normalise_start(start)
    if s["cycling"] not in WARM:
        raise BenchError(f"prepare_block: cycling {s['cycling']!r} is not a warm mode")
    if run_forecast is None:
        from .bench_run import run_forecast as run_forecast
    table = load_cases()
    cycles = sorted(_parse(c) for c in block_cycles)
    if any((b - a) != _dt.timedelta(hours=CYCLE_HOURS) for a, b in zip(cycles, cycles[1:])):
        raise BenchError(f"prepare_block: the block's cycles are not {CYCLE_HOURS}-hourly")
    if scored is None:
        block = next((b for b in table.get("blocks", []) or [] if sorted(b["cycles"]) == sorted(block_cycles)), None)
        scored = [c["cycle"] for c in (block or {}).get("cases", [])] or [_cycle_text(cycles[-1])]
    scored_t = sorted(_parse(c) for c in scored)
    first = cycles[0]
    key = _base_key(s)
    bdir = root / "starts" / key / f"_block-{first.strftime('%Y%m%d%H')}"
    every = s["recentre_every_h"]
    correction = s["correction"]

    def recentres(when: _dt.datetime) -> bool:
        return every is not None and ((when - first).total_seconds() / 3600.0) % every == 0

    def corrected(init: Path, when: _dt.datetime, tag: str, receipt: dict) -> dict:
        if not correction:
            return {"init": init, "receipt": receipt}
        c = correct(init, when, bdir / when.strftime("%Y%m%d%H") / f"correct-{tag}", correction, log=log)
        return {"init": c["init"], "receipt": {**c["receipt"], "background": receipt}}

    memo: dict[tuple[str, str], dict] = {}

    def analysis_state(when: _dt.datetime) -> dict:
        """The centre's analysis at ``when``, corrected: what a recentring forecast starts from."""
        k = ("analysis", _cycle_text(when))
        if k not in memo:
            cold = cold_start(when, s["source"], root, log=log)
            memo[k] = corrected(Path(cold["init"]), when, "analysis", cold["receipt"])
        return memo[k]

    def start_at(when: _dt.datetime) -> dict:
        """The cycle's start (what its scored forecast and, off a recentring time, its next background start from)."""
        k = ("start", _cycle_text(when))
        if k in memo:
            return memo[k]
        if when == first:
            memo[k] = analysis_state(when)
            return memo[k]
        prev = when - _dt.timedelta(hours=CYCLE_HOURS)
        origin = analysis_state(prev) if recentres(prev) else start_at(prev)
        frame = forecast_12h(origin, prev)
        cdir = bdir / when.strftime("%Y%m%d%H") / "warm"
        done = cdir / "warm-receipt.json"
        if done.is_file() and (cdir / "init.nc").is_file():
            warm = json.loads(done.read_text())
        else:
            template = cold_start(when, s["source"], root, log=log)
            warm = compose_warm(Path(template["init"]), frame["frame"], when, cdir)
            warm["template"]["door"] = template["receipt"]["door"]
            warm["background_forecast"] = frame["receipt"]
            check_no_future(warm, when)
            write_json(done, warm)
        memo[k] = corrected(cdir / "init.nc", when, "warm", warm)
        return memo[k]

    def forecast_12h(origin: dict, when: _dt.datetime) -> dict:
        """Hex's 12 h forecast from ``origin`` (a start at ``when``): its history frame at when + 12 h."""
        nxt = when + _dt.timedelta(hours=CYCLE_HOURS)
        fdir = bdir / when.strftime("%Y%m%d%H") / ("fc-" + hashlib.sha256(str(origin["init"]).encode()).hexdigest()[:8])
        frame = fdir / f"frame.{nxt.strftime('%Y-%m-%d_%H.%M.%S')}.nc"
        done = fdir / "forecast-receipt.json"
        if done.is_file() and frame.is_file():
            return {"frame": frame, "receipt": json.loads(done.read_text())}
        cold = cold_start(when, s["source"], root, log=log)
        ensure_decoded(Path(origin["init"]))
        argv = list(cold["forecast_argv"])
        argv[argv.index("--init") + 1] = str(origin["init"])
        argv[argv.index("--out") + 1] = str(fdir / "forecast")
        argv[argv.index("--scratch") + 1] = str(fdir / "scratch")
        argv[argv.index("--hours") + 1] = str(CYCLE_HOURS)
        argv += ["--init-source", f"hill-climb start {key} at {_cycle_text(when)} ({s['source']}, {s['cycling']})"]
        shutil.rmtree(fdir / "forecast", ignore_errors=True)
        r = _call_forecast(run_forecast, argv, {}, fdir, f"hexstarts-{key}-{when.strftime('%m%d%H')}")
        made = fdir / "forecast" / f"cuda-history.{nxt.strftime('%Y-%m-%d_%H.%M.%S')}.nc"
        if r.get("returncode") != 0 or not made.is_file():
            raise BenchError(f"block forecast {_cycle_text(when)} +{CYCLE_HOURS} h exited {r.get('returncode')} "
                             f"(log {r.get('log')}); {made.name} {'present' if made.is_file() else 'absent'}")
        made.replace(frame)
        # keep the frame the next cycle reads and the run's own records; the rest is regenerable output
        for p in (fdir / "forecast").glob("*.nc"):
            p.unlink()
        shutil.rmtree(fdir / "scratch", ignore_errors=True)
        for p in fdir.glob("*physics-init*"):
            p.unlink()
        receipt = {"what": "Hex 12 h forecast", "start": {"what": "forecast start", "valid": _iso(when),
                                                          "init": str(origin["init"])},
                   "frame": {"what": "Hex history frame", "path": str(frame), "valid": _iso(nxt),
                             "sha256": sha256_file(frame)},
                   "argv": argv, "seconds": r.get("seconds")}
        write_json(done, receipt)
        log(f"block {key}: forecast {_cycle_text(when)} -> {_cycle_text(nxt)} in {r.get('seconds')} s")
        return {"frame": frame, "receipt": receipt}

    with _locked(bdir / ".lock"):
        out = {}
        for when in scored_t:
            st = start_at(when)
            receipt = {"schema": BLOCK_SCHEMA, "key": key, "start": s, "block_first": _iso(first),
                       "cycle": _iso(when), "init": str(st["init"]), "init_sha256": sha256_file(Path(st["init"])),
                       "chain": st["receipt"]}
            check_no_future(receipt["chain"], when)
            out[_cycle_text(when)] = {"init": Path(st["init"]), "receipt": receipt}
        summary = {"schema": BLOCK_SCHEMA, "key": key, "start": s, "cycles": [_cycle_text(c) for c in cycles],
                   "scored": {c: {"init": str(v["init"]), "init_sha256": v["receipt"]["init_sha256"]}
                              for c, v in out.items()}}
        write_json(bdir / "block.json", summary)
    return {"starts": out, "receipt": summary}


# ------------------------------------------------------------------------------------------------------- edits

def apply_start_edits(edits: Sequence[Mapping[str, Any]], init: Path, out_dir: Path) -> dict[str, Any]:
    """The edit track's edits on top of a start (its ``apply_edits``); {"init", "receipt", "env"}."""

    module = None
    for name in EDIT_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(module, "apply_edits"):
            break
        module = None
    if module is None:
        raise BenchError(f"start.edits: no state-edit module in this build ({', '.join(EDIT_MODULES)})")
    out_dir.mkdir(parents=True, exist_ok=True)
    _copy_sidecars(init, out_dir)
    target = out_dir / "init.nc"
    receipt = dict(module.apply_edits(list(edits), init, target, suite=SUITE))
    if not target.is_file():           # only model-constant edits: the start itself
        shutil.copyfile(init, target)
    receipt["what"] = "start edits"
    return {"init": target, "receipt": receipt, "env": dict(receipt.get("forecast_env") or {})}


# ------------------------------------------------------------------------------------------------- the front door

def prepare_start(case: Mapping[str, Any], start: Mapping[str, Any] | None, root: Path, *,
                  run_forecast: Callable | None = None, log: Callable = print) -> dict[str, Any]:
    """The start a recipe's ``start`` block gives ``case``: {"init", "init_sha256", "receipt", "forecast_args",
    "env"}.  Built once per (start, case) under ROOT/starts/<key>/<case id>/ and shared by every recipe with the
    same start; the receipt names every input with its valid time and is refused if any is after the case's t0."""

    s = normalise_start(start)
    key = start_key(s)
    root = Path(root)
    t0 = cycle_datetime(dict(case))
    cdir = root / "starts" / key / case["id"]
    done = cdir / "start.json"
    if done.is_file():
        rec = json.loads(done.read_text())
        if Path(rec["init"]).is_file() and sha256_file(Path(rec["init"])) == rec["init_sha256"]:
            ensure_decoded(Path(rec["init"]))
            return {k: rec[k] for k in ("init", "init_sha256", "receipt", "forecast_args", "env")}
    t_begin = time.time()
    with _locked(cdir / ".lock"):
        if s["cycling"] in WARM:
            block = _block_for(case, load_cases())
            made = prepare_block(block["cycles"], s, root, run_forecast,
                                 scored=[c["cycle"] for c in block.get("cases", [])], log=log)
            base = made["starts"][case["cycle"]]
            init, chain = Path(base["init"]), base["receipt"]
        else:
            cold = cold_start(t0, s["source"], root, log=log)
            init, chain = Path(cold["init"]), cold["receipt"]
            if s["cycling"] == "cold+correction":
                c = correct(init, t0, root / "starts" / _base_key(s) / case["id"] / "correct", s["correction"],
                            log=log)
                init, chain = Path(c["init"]), {**c["receipt"], "background": chain}
        env: dict[str, str] = {}
        if s["edits"]:
            e = apply_start_edits(s["edits"], init, cdir / "edited")
            init, env = Path(e["init"]), e["env"]
            chain = {**e["receipt"], "before_edits": chain}
        ensure_decoded(init)
        receipt = {"schema": SCHEMA, "key": key, "case": case["id"], "t0": _iso(t0), "start": s,
                   "init": str(init), "init_sha256": sha256_file(init), "chain": chain,
                   "seconds": round(time.time() - t_begin, 1)}
        receipt["inputs_checked"] = check_no_future(receipt["chain"], t0)
        label = f"hill-climb start {key}: {s['source']} {s['cycling']}" + (
            f" every {s['recentre_every_h']} h" if s["recentre_every_h"] else "") + (
            " + correction" if s["correction"] else "") + (" + edits" if s["edits"] else "") + f" at {case['cycle']}"
        rec = {"init": str(init), "init_sha256": receipt["init_sha256"], "receipt": receipt,
               "forecast_args": ["--init-source", label], "env": env}
        write_json(done, rec)
    log(f"start {key} for {case['id']}: {init} ({receipt['seconds']} s)")
    return rec


# ---------------------------------------------------------------------------------------------- the reference row

def mixed_start_mean(case_runs: Mapping[str, Mapping[str, Path]], out_dir: Path, root: Path | None = None, *,
                     final: bool = True) -> dict:
    """The mixed-start mean, a labelled reference row: per case, the mean of the members' reduced packs (their
    forecasts' scored form: fields, observation equivalents, daily rain), scored by the bench's scorer.

    ``case_runs`` maps a case id to {member label (its start source): run folder holding reduced.npz and
    case-run.json}; every case must have the same members.  A mean of fields is smoother than any member, which by
    itself lowers RMSE: the row is a reference, not a recipe, and its members are scored beside it."""

    from . import bench, bench_truth

    out_dir = Path(out_dir)
    labels = {tuple(sorted(m)) for m in case_runs.values()}
    if len(labels) != 1:
        raise BenchError(f"mixed-start mean: the cases have different members {sorted(labels)}")
    label = "mixed-start-mean(" + ",".join(next(iter(labels))) + ")"
    members: dict[str, dict] = {}
    dirs = {}
    for case_id, runs in sorted(case_runs.items()):
        packs = {name: Path(run) / "reduced.npz" for name, run in sorted(runs.items())}
        for p in packs.values():
            if not p.is_file():
                raise BenchError(f"mixed-start mean: {p} is absent")
        data = bench_truth.mean_packs([p for p in packs.values()])
        cdir = out_dir / case_id
        digest = bench_truth.save_pack(cdir / "reduced.npz", data)
        members[case_id] = {name: {"run": str(Path(runs[name])), "reduced_sha256": sha256_file(p),
                                   "case_run": str(Path(runs[name]) / "case-run.json"),
                                   "case_run_sha256": sha256_file(Path(runs[name]) / "case-run.json")
                                   if (Path(runs[name]) / "case-run.json").is_file() else None}
                            for name, p in packs.items()}
        write_json(cdir / "case-run.json", {"case": case_id, "reduced_sha256": digest, "reference": label,
                                            "mean_of": members[case_id]})
        dirs[case_id] = cdir
    scores = bench.score_runs(dirs, root, final=final)
    row = {"reference": label,
           "note": "a mean of fields is smoother than any member, which by itself lowers RMSE; a reference row, "
                   "not a recipe; its members are scored beside it", "members": members, "scores": scores}
    write_json(out_dir / "mixed-start-mean.json", row)
    return row

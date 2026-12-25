# SPDX-License-Identifier: Apache-2.0
"""The start track's correction: a short fit of a global start to observations from before its start time.

EXPERIMENTAL, off by default.  Nothing here runs unless the bench's start module calls :func:`correct_start` for a
recipe whose ``start.correction`` names an engine; no start and no forecast changes because this module exists.

One engine, ``woof-rda-global-4dvar``: WOOF-RDA's global 4D-Var driver
(``woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar``, recast-woof-rda, Apache-2.0) run as a subprocess of an
installed package.  None of its code is copied here.  Its observation ingester (``obs_ingest.py`` in the same
package) is run the same way, by an interpreter that carries ecCodes (an installed recast-woof-rda does).

Where WOOF-RDA is (no path is ever part of a recipe):

* ``GPUWM_HEX_HILLCLIMB_RDA_PYTHON``: the interpreter that runs the driver (default: this one), the same setting the
  observation decoder reads;
* ``GPUWM_HEX_HILLCLIMB_RDA_PYTHONPATH``: a folder put first on that interpreter's ``PYTHONPATH`` (a checkout's
  ``recast-woof-rda`` folder), when the package is not installed in it;
* ``WOOF_HEX_WOOF_RDA_INGEST_PYTHON``: the interpreter that runs the ingester (default: the driver's).

THE NO-FUTURE RULE: no observation valid at or after the start time t0 reaches the start.  It holds by construction
and is checked before and after the driver runs:

1. The ingester is asked for the observations in ``[t0 - W, t0 - 1 s]`` (W = ``window_minutes``, at most 90).  An
   observation's time is the report time the GDAS prepbufr gives, the cycle time plus the report's DHR, so a
   radiosonde launched before t0 counts as before t0.
2. :func:`check_obs_before_t0` opens every family's file and refuses, naming the family and the time, if any epoch is
   at or after t0, before t0 - W, or not a number.  :func:`correct_start` runs it on the folder it hands the driver,
   immediately before the driver starts.
3. The driver runs in its default slot mode (never ``--true-obs-time``, never an FGAT window) with
   ``--start-time-iso t0``.  In that mode it keeps the observations within 90 minutes of t0 and puts every one at or
   before t0 + 3.75 min in slot 0, the analysis time; every observation here is before t0, so all of them sit at t0
   and the fit is a 3D-Var-like fit at t0 through the model's short window.  The driver's own receipt is read back
   and the correction refused, its analysis discarded, if any observation landed in a later slot.

The ingester writes a station-disjoint 75 % train / 25 % withheld split; the driver assimilates train only
(``split_withheld`` False).  The withheld quarter belongs to the bench's scorer: it is counted here, never read.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from . import pool
from .. import card_queue
from ..netcdf_lock import NETCDF

ENGINE = "woof-rda-global-4dvar"
DRIVER_MODULE = "woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar"
#: The ingester, relative to the ``woof_rda`` package folder.
INGEST_SCRIPT = ("engines", "global_4dvar", "obs_ingest.py")
FAMILIES = ("global_raob", "global_aircraft", "global_sfc", "global_satwnd", "global_gpsro")
#: The driver's default-mode observation window, in minutes either side of t0
#: (``load_and_partition_train_obs_for_8gpu(win_half_min=90.0)``): an observation older than this never reaches the fit.
DRIVER_HALF_WINDOW_MIN = 90.0
#: NCAR GDEX ds337.0: the GDAS prepbufr of one day, four cycles, about 122 MB.
PREPBUFR_URL = "https://data.gdex.ucar.edu/d337000/tarfiles/{year}/prepbufr.{ymd}.nr.tar.gz"
PREPBUFR_MEMBER = "prepbufr.gdas.{ymd}.t{hh}z.nr"
#: A GDAS cycle's prepbufr carries the reports within 3 h of the cycle time.
CYCLE_HALF_SPAN = timedelta(hours=3)
#: The job's name on a host with a card queue (:mod:`.pool`); without one the fit runs on the visible card.
POOL_NAME = "hex-start-correction"
ENV_PYTHON, ENV_PATH = pool.RDA_PYTHON[0], pool.RDA_PATH[0]
ENV_INGEST_PYTHON = "WOOF_HEX_WOOF_RDA_INGEST_PYTHON"
TOKEN_ENV = "WOOF_HEX_CORRECTION_TOKEN"
OBS_RECEIPT = "prestart-obs-receipt.json"
RECEIPT_NAME = "init.nc.correction.json"
FAILED_RECEIPT_NAME = "init.nc.correction-failed.json"
DRIVER_RECEIPT = "receipt_native_15km_4dvar.json"
#: Copied beside the corrected start: the gfs_v17 forecast start reads the first; the other two record the start's
#: source analysis and its soil.
SIDECARS = ("init-source-receipt.json", "init.nc.provenance.json", "init.nc.soil-remap.json",
            "init.nc.two-metre.npz")
REQUIRED_SIDECARS = ("init-source-receipt.json",)
#: The fields the driver's analysis changes; each must be finite everywhere.
ANALYSIS_FIELDS = ("theta", "rho", "qv", "u")
#: The species the driver's hex model (TEMPO) reads from its start.  A start built from a source without them (the
#: ifs start has no ice, snow, graupel or number concentrations) is fitted from a copy that carries them at zero,
#: hex's own cold-start value for these species (woof.hex.init_physics.source_absent_fill); the corrected start keeps
#: the original's variables, so the forecast fills them as it would for the uncorrected start.
FIT_SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "nc", "ni", "nr")
OBSERVATION_TIME = ("the report time the GDAS prepbufr gives: the cycle time plus the report's DHR (a radiosonde "
                    "launched before t0 counts as before t0)")

#: The engine and its measured settings.  A recipe's ``start.correction`` names the engine and may override any other
#: key.  Measured on one 32 GB card (RTX 5090) at 2025-02-15T00, the 60 km x1.163842 55-level gfs start, 307,706 train
#: observation scalars (that run's init.nc.correction.json): the two ranks' own card memory peaked
#: at 24,994 MiB; their host memory at 77,298 MiB (the pool's figure), nearly all of it the adjoint's tape in pinned
#: host memory (the driver tapes a multi-rank step whole); J 140,872 -> 111,159 (-21.1 %) in 12 iterations of about
#: 6 s; the driver took 603 s on the first run of a machine (455 s of it one-time table, helper and kernel fetches)
#: and builds its model in 13 s once they are cached.
DEFAULTS: dict[str, Any] = {
    "engine": ENGINE,
    "window_minutes": 90,     # observations from [t0 - 90 min, t0 - 1 s]
    "dt_s": 360.0,            # the driver's 60 km step
    "n_steps": 1,             # every observation sits at t0 (with --obs-steps 0,1: J as with 2 steps, measured)
    "max_iters": 12,          # L-BFGS iterations
    "ranks": 2,               # the driver needs two ranks; both run on the one leased card
    "max_vram_gib": 13.0,     # per rank
    "hbm_cache_frac": 0.9,    # of max_vram_gib, for the adjoint's snapshots; the rest go to pinned host memory
    "fd_check": True,         # the driver's one-sided gradient check before the minimiser (one forward)
    # Every observation is fitted on the window's first state (the driver's step 0 is the start itself), so the reverse
    # sweep through the window carries a zero cotangent: these two set its memory and time, never the gradient.
    "tempo_ad_mode": "passthrough",
    "freeze_pbl_ad": True,
    "max_wall_s": 0.0,        # the driver's graceful early stop (0: none)
    "vram_mib": 28000,        # the pool lease's card memory (measured 24,994 MiB)
    "host_mib": 75000,        # the pool lease's host memory (measured 77,298 MiB; one lease got 75,776 at most there)
    "est_s": 300,             # the pool lease's expected hold (warm caches; 604 s on a machine's first run)
}

_NUMBER = (int, float)
#: key -> the words the driver takes for it
_CHOICES: dict[str, tuple[str, ...]] = {"tempo_ad_mode": ("auto", "full", "damped", "passthrough")}
#: key -> (types, lower bound, lower bound inclusive, upper bound or None)
_RULES: dict[str, tuple[tuple[type, ...], float, bool, float | None]] = {
    "window_minutes": (_NUMBER, 0.0, False, DRIVER_HALF_WINDOW_MIN),
    "dt_s": (_NUMBER, 0.0, False, None),
    "n_steps": ((int,), 1, True, None),
    "max_iters": ((int,), 1, True, None),
    "ranks": ((int,), 2, True, None),
    "max_vram_gib": (_NUMBER, 0.0, False, None),
    "hbm_cache_frac": (_NUMBER, 0.0, False, 1.0),
    "fd_check": ((bool,), 0, True, None),
    "freeze_pbl_ad": ((bool,), 0, True, None),
    "max_wall_s": (_NUMBER, 0.0, True, None),
    "vram_mib": ((int,), 1, True, None),
    "host_mib": ((int,), 1, True, None),
    "est_s": (_NUMBER, 0.0, False, None),
}


class CorrectionRefused(ValueError):
    """The correction was refused before or after the card ran: a setting, a missing package, a card too small."""


class ObsTimeRefusal(CorrectionRefused):
    """An observation at or after t0, or outside the correction's window, would have reached the start."""


class CorrectionFailed(RuntimeError):
    """The ingester or the driver ran and failed; the message carries its log's last lines."""


# ---------------------------------------------------------------------------------------------------------------
# settings

def validate_correction(correction: Mapping[str, Any]) -> dict[str, Any]:
    """The recipe's ``start.correction`` merged over :data:`DEFAULTS`; refuses an unknown engine or key by name."""
    if not isinstance(correction, Mapping):
        raise CorrectionRefused(f"start.correction must be an object, not {type(correction).__name__}")
    if "engine" not in correction:
        raise CorrectionRefused(f"start.correction names no engine; the one engine is {ENGINE!r}")
    if correction["engine"] != ENGINE:
        raise CorrectionRefused(f"start.correction engine {correction['engine']!r} is not known; "
                                f"the one engine is {ENGINE!r}")
    unknown = sorted(str(key) for key in correction if key not in DEFAULTS)
    if unknown:
        raise CorrectionRefused(f"start.correction key(s) {', '.join(unknown)} are not known; the keys are "
                                f"{', '.join(sorted(DEFAULTS))}")
    settings = dict(DEFAULTS)
    for key, value in correction.items():
        if key == "engine":
            continue
        if key in _CHOICES:
            if value not in _CHOICES[key]:
                raise CorrectionRefused(f"start.correction {key} must be one of {', '.join(_CHOICES[key])}, "
                                        f"not {value!r}")
            settings[key] = value
            continue
        types, low, inclusive, high = _RULES[key]
        is_bool = isinstance(value, bool)
        if (bool in types) != is_bool or not isinstance(value, types):
            kind = " or ".join(t.__name__ for t in types)
            raise CorrectionRefused(f"start.correction {key} must be {kind}, not {value!r}")
        if not is_bool:
            if not math.isfinite(float(value)) or (value < low if inclusive else value <= low) \
                    or (high is not None and value > high):
                bound = f"{'>=' if inclusive else '>'} {low:g}" + (f" and <= {high:g}" if high is not None else "")
                why = (" (the driver keeps observations within 90 minutes of t0 only)"
                       if key == "window_minutes" else "")
                raise CorrectionRefused(f"start.correction {key} must be {bound}, not {value!r}{why}")
        settings[key] = value
    return settings


# ---------------------------------------------------------------------------------------------------------------
# times

def utc(t0: datetime) -> datetime:
    """t0 as an aware UTC datetime; a naive one is read as UTC."""
    if not isinstance(t0, datetime):
        raise CorrectionRefused(f"t0 must be a datetime, not {type(t0).__name__}")
    return t0.replace(tzinfo=timezone.utc) if t0.tzinfo is None else t0.astimezone(timezone.utc)


def iso(t: datetime) -> str:
    return utc(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def obs_window(t0: datetime, window_minutes: float) -> tuple[datetime, datetime]:
    """``(t0 - W, t0 - 1 s)``: the ingester's window, both ends included."""
    t0 = utc(t0)
    return t0 - timedelta(minutes=float(window_minutes)), t0 - timedelta(seconds=1)


def prepbufr_cycles(t0: datetime, window_minutes: float) -> list[datetime]:
    """The GDAS cycles whose prepbufr (cycle +- 3 h) holds some of the window."""
    start, end = obs_window(t0, window_minutes)
    cycle = start.replace(hour=start.hour // 6 * 6, minute=0, second=0, microsecond=0) - timedelta(hours=6)
    cycles = []
    while cycle - CYCLE_HALF_SPAN <= end:
        if cycle + CYCLE_HALF_SPAN > start:
            cycles.append(cycle)
        cycle += timedelta(hours=6)
    return cycles


# ---------------------------------------------------------------------------------------------------------------
# the no-future check

def check_obs_before_t0(obs_dir: Path, t0: datetime, window_minutes: float) -> dict[str, dict[str, Any]]:
    """Open every family's file and refuse any observation at or after t0 or before t0 - W.

    Returns, per family, the epoch range and the train and withheld counts.  THE BREAKAGE THIS PREVENTS: an
    observation from the start time or after it fitted into the start, which the bench scores as a forecast.
    """
    import numpy as np

    t0 = utc(t0)
    hi = t0.timestamp()
    lo = hi - 60.0 * float(window_minutes)
    stats: dict[str, dict[str, Any]] = {}
    for family in FAMILIES:
        path = Path(obs_dir) / f"{family}.npz"
        if not path.is_file():
            raise ObsTimeRefusal(f"{family}: {path} is missing, so its observations' times cannot be checked")
        with np.load(path, allow_pickle=False) as data:
            epoch = np.asarray(data["epoch"], dtype=np.float64).ravel()
            withheld = np.asarray(data["split_withheld"], dtype=bool).ravel()
        if epoch.size != withheld.size:
            raise ObsTimeRefusal(f"{family}: {epoch.size} epochs and {withheld.size} split flags in {path}")
        if not np.all(np.isfinite(epoch)):
            raise ObsTimeRefusal(f"{family}: {int(np.sum(~np.isfinite(epoch)))} observation(s) in {path} have no "
                                 "time, so they cannot be shown to be before t0")
        if epoch.size:
            late = epoch >= hi
            if np.any(late):
                raise ObsTimeRefusal(
                    f"{family}: {int(late.sum())} observation(s) at or after t0 {iso(t0)}, the latest at "
                    f"{_epoch_iso(float(epoch.max()))} ({path})")
            early = epoch < lo
            if np.any(early):
                raise ObsTimeRefusal(
                    f"{family}: {int(early.sum())} observation(s) before the window's start "
                    f"{_epoch_iso(lo)}, the earliest at {_epoch_iso(float(epoch.min()))} ({path})")
        stats[family] = {
            "n_total": int(epoch.size),
            "n_train": int((~withheld).sum()),
            "n_withheld": int(withheld.sum()),
            "epoch_min_utc": _epoch_iso(float(epoch.min())) if epoch.size else None,
            "epoch_max_utc": _epoch_iso(float(epoch.max())) if epoch.size else None,
        }
    return stats


def _epoch_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------------------------
# WOOF-RDA

def locate_woof_rda(python: str | None = None, woof_rda_path: str | Path | None = None) -> dict[str, Any]:
    """Where the driver's interpreter finds WOOF-RDA; refuses by name when it cannot import the driver."""
    python = str(python or pool.setting(pool.RDA_PYTHON) or sys.executable)
    extra = woof_rda_path or pool.setting(pool.RDA_PATH)
    env = _driver_env(extra)
    env["CUDA_VISIBLE_DEVICES"] = ""   # the probe imports; it never opens a card outside the pool
    probe = ("import json, importlib, woof_rda\n"
             f"importlib.import_module({DRIVER_MODULE!r})\n"
             "importlib.import_module('woof_rda.engines.fourdvar.distributed_4dvar')\n"
             "print(json.dumps({'version': woof_rda.__version__, 'package_dir': __import__('os').path.dirname("
             "woof_rda.__file__)}))\n")
    try:
        done = subprocess.run([python, "-c", probe], env=env, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CorrectionRefused(f"woof_rda: the driver's interpreter {python} could not be run: {error}") from None
    if done.returncode != 0:
        tail = " | ".join(done.stderr.strip().splitlines()[-3:])
        raise CorrectionRefused(
            f"woof_rda is not importable by {python} (PYTHONPATH first entry {extra or 'none'}): {tail}. Install "
            f"recast-woof-rda (it brings recast-woof) in an interpreter and name it in {ENV_PYTHON}, or name a "
            f"checkout in {ENV_PATH} for an interpreter that has recast-woof")
    found = json.loads(done.stdout.strip().splitlines()[-1])
    return {"version": found["version"], "package_dir": found["package_dir"], "python": python,
            "pythonpath_first": str(extra) if extra else None, "driver_module": DRIVER_MODULE}


def _driver_env(extra: str | Path | None, base: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    if extra:
        env["PYTHONPATH"] = os.pathsep.join([str(extra), *[p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                                                            if p]])
    return env


def _ingest_python(rda: Mapping[str, Any], ingest_python: str | None) -> str:
    python = str(ingest_python or os.environ.get(ENV_INGEST_PYTHON) or rda["python"])
    done = subprocess.run([python, "-I", "-c", "import eccodes, numpy"], capture_output=True, text=True,
                          timeout=120)
    if done.returncode != 0:
        tail = " | ".join(done.stderr.strip().splitlines()[-2:])
        raise CorrectionRefused(f"the observation ingester needs ecCodes and NumPy, which {python} lacks ({tail}); "
                                f"name an interpreter that has them in {ENV_INGEST_PYTHON}")
    return python


def ingest_argv(python: str, script: Path, raw_dir: Path, out_dir: Path, t0: datetime,
                window_minutes: float) -> list[str]:
    start, end = obs_window(t0, window_minutes)
    return [str(python), "-I", str(script), "--raw-dir", str(raw_dir), "--out-dir", str(out_dir),
            "--start-utc", iso(start), "--end-utc", iso(end)]


def driver_argv(python: str, settings: Mapping[str, Any], *, grid_nc: Path, init_nc: Path, obs_dir: Path,
                out_dir: Path, t0: datetime) -> list[str]:
    """The driver's command, without ``--gpus`` (:func:`card_argv` adds the leased card).

    Never ``--true-obs-time`` and never ``--fgat-window-minutes``: the no-future rule rests on the default slot mode.
    """
    argv = [str(python), "-m", DRIVER_MODULE,
            "--grid-nc", str(grid_nc), "--init-nc", str(init_nc), "--obs-dir", str(obs_dir),
            "--out-dir", str(out_dir), "--out-name", "init.nc", "--start-time-iso", iso(t0),
            "--dt-s", f"{float(settings['dt_s']):g}", "--n-steps", str(int(settings["n_steps"])),
            "--max-iters", str(int(settings["max_iters"])),
            "--max-vram-gib", f"{float(settings['max_vram_gib']):g}",
            "--hbm-cache-frac", f"{float(settings['hbm_cache_frac']):g}",
            "--max-wall-s", f"{float(settings['max_wall_s']):g}"]
    # The slots, named: left to the driver, n_steps 1 gives [0, 0, 1] and every observation in slot 0 is counted twice
    # (J at iteration 0 doubled, 2025-02-15T00, WOOF-RDA 1.2.7).
    n = int(settings["n_steps"])
    argv += ["--obs-steps", ",".join(str(step) for step in sorted({0, n // 2, n}))]
    argv += ["--tempo-ad-mode", str(settings["tempo_ad_mode"])]
    argv.append("--freeze-pbl-diff-coeff-ad" if settings["freeze_pbl_ad"] else "--no-freeze-pbl-diff-coeff-ad")
    if not settings["fd_check"]:
        argv.append("--no-fd-check")
    return argv


#: Runs on the leased card: stamps the start, puts every rank on the lease's first card (the physical index the
#: card queue granted, :mod:`woof.hex.card_queue` ``CARDS`` under its standard name, then the site's; a queue's
#: CUDA_VISIBLE_DEVICES may be a UUID, which the driver's ``--gpus`` cannot take) and sends the driver's output to its
#: log. ``{cards}`` is that shell word.
_CARD_SCRIPT = ('date +%s.%N > "$1"; log=$2; n=$3; shift 3; c={cards}; c=${{c%%,*}}; g=$c; i=1; '
                'while [ "$i" -lt "$n" ]; do g=$g,$c; i=$((i+1)); done; exec "$@" --gpus "$g" > "$log" 2>&1')


def _granted_card_word() -> str:
    """``${CARD_QUEUE_CARDS:-${<site>CARDS:-0}}``: the first granted card the queue names, else card 0."""
    word = "0"
    for key in reversed(card_queue.names(card_queue.CARDS)):
        word = "${%s:-%s}" % (key, word)
    return word


def card_argv(driver: Sequence[str], ranks: int, log: Path, stamp: Path) -> list[str]:
    script = _CARD_SCRIPT.format(cards=_granted_card_word())
    return ["sh", "-c", script, "hex-correction", str(stamp), str(log), str(int(ranks)), *driver]


def pool_runner(settings: Mapping[str, Any], name: str = POOL_NAME) -> Callable[[list[str], dict], int]:
    """``run_card`` through the host's card queue when it has one (one card, the settings' card and host memory and
    hold), else on the visible card."""

    def run(argv: list[str], env: dict) -> int:
        lease = pool.prefix(name, est_s=settings["est_s"], vram_mib=settings["vram_mib"], host_mib=settings["host_mib"])
        if not lease and not card_queue.granted(env):
            env = {**env, card_queue.names(card_queue.CARDS)[0]: visible_card(env, int(settings["vram_mib"]))}
        return subprocess.run([*lease, *argv], env=env).returncode

    return run


def visible_card(env: Mapping[str, str], need_mib: int = 0) -> str:
    """The physical index of the first card CUDA_VISIBLE_DEVICES names (an index, a UUID, or a UUID's beginning); with
    it unset, of the first card that holds the run.  The driver sets each rank's card by that index."""
    said = [word.strip() for word in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if word.strip()]
    if said and said[0].isdigit():
        return said[0]
    done = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.total", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=60)
    cards = [[part.strip() for part in line.split(",")] for line in done.stdout.splitlines() if line.count(",") == 2]
    for index, uuid_, total in cards:
        if (uuid_.startswith(said[0]) if said else int(float(total)) >= int(need_mib)):
            return index
    if said:
        raise CorrectionRefused(f"CUDA_VISIBLE_DEVICES names {said[0]}, which is no card nvidia-smi lists here")
    return "0"


def card_memory_mib() -> list[int]:
    """Each visible card's total memory, from nvidia-smi."""
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CorrectionRefused(f"no card can be seen: nvidia-smi could not run ({error})") from None
    sizes = [int(float(line)) for line in done.stdout.split() if line.strip()]
    if done.returncode != 0 or not sizes:
        raise CorrectionRefused(f"no card can be seen: nvidia-smi rc={done.returncode} {done.stderr.strip()}")
    return sizes


# ---------------------------------------------------------------------------------------------------------------
# observations

def prepare_obs(t0: datetime, cache_dir: Path, window_minutes: float = DEFAULTS["window_minutes"], *,
                python: str | None = None, woof_rda_path: str | Path | None = None,
                ingest_python: str | None = None) -> Path:
    """The train/withheld observation bundles of ``[t0 - W, t0 - 1 s]``, cached per t0 and W under ``cache_dir``.

    Fetches the GDAS prepbufr day tarball(s) from NCAR GDEX ds337.0 once per day into ``cache_dir/raw``, takes the
    cycle member(s) that hold the window, runs WOOF-RDA's ingester on them and checks every epoch
    (:func:`check_obs_before_t0`) before the folder is published.
    """
    t0 = utc(t0)
    validate_correction({"engine": ENGINE, "window_minutes": window_minutes})
    cache_dir = Path(cache_dir)
    out = cache_dir / f"prestart-{t0:%Y%m%dT%H%M}Z-w{float(window_minutes):g}"
    if (out / OBS_RECEIPT).is_file():
        check_obs_before_t0(out, t0, window_minutes)
        return out
    rda = locate_woof_rda(python, woof_rda_path)
    ingest_py = _ingest_python(rda, ingest_python)
    script = Path(rda["package_dir"]).joinpath(*INGEST_SCRIPT)
    if not script.is_file():
        raise CorrectionRefused(f"woof_rda {rda['version']} at {rda['package_dir']} has no observation ingester "
                                f"{script}")
    stage = cache_dir / f".{out.name}.{uuid.uuid4().hex[:8]}"
    raw = stage / "raw"
    raw.mkdir(parents=True)
    try:
        sources = []
        for cycle in prepbufr_cycles(t0, window_minutes):
            tarball = fetch_prepbufr_day(cycle, cache_dir / "raw")
            member = extract_cycle(tarball, cycle, raw)
            sources.append({"cycle": iso(cycle), "url": PREPBUFR_URL.format(year=cycle.year, ymd=f"{cycle:%Y%m%d}"),
                            "tarball": str(tarball), "tarball_sha256": _sha256(tarball),
                            "member": member.name, "member_bytes": member.stat().st_size,
                            "member_sha256": _sha256(member)})
        argv = ingest_argv(ingest_py, script, raw, stage, t0, window_minutes)
        began = time.monotonic()
        with open(stage / "ingest.log", "w", encoding="utf-8") as log:
            rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode
        wall = round(time.monotonic() - began, 2)
        if rc != 0:
            raise CorrectionFailed(f"the observation ingester failed rc={rc}: {_tail(stage / 'ingest.log')}")
        stats = check_obs_before_t0(stage, t0, window_minutes)
        start, end = obs_window(t0, window_minutes)
        receipt = {
            "schema": "gpuwm-hex.bench-correction.prestart-obs/v1",
            "start_time": iso(t0),
            "obs_window": [iso(start), iso(end)],
            "window_minutes": window_minutes,
            "observation_time": OBSERVATION_TIME,
            "sources": sources,
            "ingester": {"argv": argv, "woof_rda_version": rda["version"], "script": str(script),
                         "script_sha256": _sha256(script), "wall_s": wall},
            "families": stats,
        }
        (stage / OBS_RECEIPT).write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
        shutil.rmtree(raw)   # the cycle member is made again from the cached day tarball
        try:
            os.replace(stage, out)
        except OSError:
            if not (out / OBS_RECEIPT).is_file():
                raise
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    check_obs_before_t0(out, t0, window_minutes)
    return out


def fetch_prepbufr_day(cycle: datetime, raw_cache: Path) -> Path:
    """The day's prepbufr tarball, downloaded once into ``raw_cache``."""
    raw_cache = Path(raw_cache)
    raw_cache.mkdir(parents=True, exist_ok=True)
    path = raw_cache / f"prepbufr.{cycle:%Y%m%d}.nr.tar.gz"
    if path.is_file() and path.stat().st_size > 0:
        return path
    url = PREPBUFR_URL.format(year=cycle.year, ymd=f"{cycle:%Y%m%d}")
    part = path.with_name(path.name + f".{uuid.uuid4().hex[:8]}.part")
    try:
        # Fetched again on a transient failure or a body cut short (woof.hex.net_retry).
        from ..net_retry import copy_url
        copy_url(url, part, timeout=120)
        with tarfile.open(part, "r:gz") as archive:   # a truncated download fails here, not in the ingester
            archive.getnames()
        os.replace(part, path)
    except Exception as error:
        raise CorrectionFailed(f"the GDAS prepbufr of {cycle:%Y-%m-%d} could not be fetched from {url}: {error}") \
            from None
    finally:
        if part.exists():
            part.unlink()
    return path


def extract_cycle(tarball: Path, cycle: datetime, dest: Path) -> Path:
    """The cycle's member of the day tarball, written under a name chosen here (no path from the archive is used)."""
    want = PREPBUFR_MEMBER.format(ymd=f"{cycle:%Y%m%d}", hh=f"{cycle:%H}")
    with tarfile.open(tarball, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile() and member.name.rsplit("/", 1)[-1] == want:
                source = archive.extractfile(member)
                target = Path(dest) / want
                with source, open(target, "wb") as sink:
                    shutil.copyfileobj(source, sink, 1 << 20)
                return target
    raise CorrectionFailed(f"{tarball} has no member {want}")


# ---------------------------------------------------------------------------------------------------------------
# the start

def init_time(init_nc: Path) -> str:
    """The start's ``xtime`` (``YYYY-MM-DD_HH:MM:SS``)."""
    import netCDF4
    import numpy as np

    with NETCDF, netCDF4.Dataset(str(init_nc), "r") as ds:
        if "xtime" not in ds.variables:
            raise CorrectionRefused(f"{init_nc} has no xtime, so its time cannot be checked against t0")
        raw = np.ma.getdata(ds.variables["xtime"][:])
    if raw.dtype.kind in "UO":   # netCDF4 joined the characters itself
        return str(raw.ravel()[0]).strip().strip("\x00")
    first = raw[0] if raw.ndim > 1 else raw
    return b"".join(np.asarray(first, dtype="S1").ravel().tolist()).decode("ascii", "replace").strip().strip("\x00")


def nonfinite_counts(init_nc: Path) -> dict[str, int]:
    import netCDF4
    import numpy as np

    counts = {}
    with NETCDF, netCDF4.Dataset(str(init_nc), "r") as ds:
        for name in ANALYSIS_FIELDS:
            if name in ds.variables:
                values = np.asarray(ds.variables[name][0], dtype=np.float64)
                counts[name] = int(values.size - np.count_nonzero(np.isfinite(values)))
    return counts


def absent_species(init_nc: Path) -> list[str]:
    import netCDF4

    with NETCDF, netCDF4.Dataset(str(init_nc), "r") as ds:
        names = set(ds.variables)
    if "qv" not in names:
        raise CorrectionRefused(f"{init_nc} has no qv; the fit needs the start's water vapour")
    return [name for name in FIT_SPECIES if name not in names]


def start_for_fit(init_nc: Path, target: Path, species: Sequence[str]) -> None:
    """A copy of the start carrying ``species`` at zero, shaped as qv."""
    import netCDF4
    import numpy as np

    shutil.copyfile(init_nc, target)
    with NETCDF, netCDF4.Dataset(str(target), "r+") as ds:
        qv = ds.variables["qv"]
        for name in species:
            var = ds.createVariable(name, qv.dtype, qv.dimensions)
            var[:] = np.zeros(qv.shape, dtype=qv.dtype)


def write_back(original: Path, analysis: Path, target: Path) -> list[str]:
    """``target``: a copy of ``original`` with every time-dependent field the analysis changed; returns their names."""
    import netCDF4
    import numpy as np

    shutil.copyfile(original, target)
    changed = []
    with NETCDF, netCDF4.Dataset(str(analysis), "r") as src, netCDF4.Dataset(str(target), "r+") as dst:
        for name, var in dst.variables.items():
            if "Time" not in var.dimensions or name not in src.variables or var.dtype.kind not in "fiu":
                continue
            new = np.ma.getdata(src.variables[name][:])
            old = np.ma.getdata(var[:])
            if new.shape != old.shape or not np.array_equal(new, old, equal_nan=var.dtype.kind == "f"):
                var[:] = new
                changed.append(name)
    return changed


def static_from_receipt(init_dir: Path) -> Path:
    """The static file the start was built on (``--static`` of the init's own argv, init-source-receipt.json)."""
    receipt = json.loads((Path(init_dir) / "init-source-receipt.json").read_text(encoding="utf-8"))
    argv = receipt.get("init_argv") or []
    if "--static" in argv[:-1]:
        static = Path(argv[argv.index("--static") + 1])
        if static.is_file():
            return static
        raise CorrectionRefused(f"the start's static file {static} (init-source-receipt.json) is gone")
    raise CorrectionRefused(f"{init_dir}/init-source-receipt.json names no --static; pass static_nc")


def correct_start(init_dir: Path, t0: datetime, out_dir: Path, correction: Mapping[str, Any], *,
                  run_card: Callable[[list[str], dict], int] | None = None,
                  obs_cache_dir: Path | None = None, python: str | None = None,
                  woof_rda_path: str | Path | None = None, ingest_python: str | None = None,
                  static_nc: Path | None = None) -> dict[str, Any]:
    """Fit the start in ``init_dir`` to the observations of ``[t0 - W, t0 - 1 s]``; write ``out_dir/init.nc``.

    ``out_dir/init.nc`` is the driver's analysis: a copy of the start with theta, rho, qv and u (and the surface
    diagnostics) changed.  The sidecars (:data:`SIDECARS`) are copied beside it and the receipt is written to
    ``out_dir/init.nc.correction.json`` and returned.  ``run_card(argv, env)`` runs a command on a card and returns
    its exit code; None runs it through the host's card queue, or on the visible card without one
    (:func:`pool_runner`).
    """
    began = time.monotonic()
    settings = validate_correction(correction)
    t0 = utc(t0)
    init_dir, out_dir = Path(init_dir), Path(out_dir)
    init_nc = init_dir / "init.nc"
    if not init_nc.is_file():
        raise CorrectionRefused(f"no start to correct: {init_nc} is missing")
    if out_dir.resolve() == init_dir.resolve():
        raise CorrectionRefused(f"out_dir {out_dir} is the start's own folder; the corrected start would overwrite it")
    for name in REQUIRED_SIDECARS:
        if not (init_dir / name).is_file():
            raise CorrectionRefused(f"{init_dir / name} is missing; the gfs_v17 forecast start reads it beside the "
                                    "start, so a corrected start must carry a copy")
    want = t0.strftime("%Y-%m-%d_%H:%M:%S")
    have = init_time(init_nc)
    if have != want:
        raise CorrectionRefused(f"the start {init_nc} is at {have}, not t0 {want}")
    static = Path(static_nc) if static_nc else static_from_receipt(init_dir)
    rda = locate_woof_rda(python, woof_rda_path)
    cards = card_memory_mib()
    if max(cards) < int(settings["vram_mib"]):
        raise CorrectionRefused(f"the card cannot hold the run: it needs {settings['vram_mib']} MiB of card memory "
                                f"and the largest card here has {max(cards)} MiB")
    W = settings["window_minutes"]
    cache = Path(obs_cache_dir) if obs_cache_dir else _default_cache()
    ingest_began = time.monotonic()
    obs_dir = prepare_obs(t0, cache, W, python=rda["python"], woof_rda_path=rda["pythonpath_first"],
                          ingest_python=ingest_python)
    obs_wall = round(time.monotonic() - ingest_began, 2)
    obs_receipt = json.loads((obs_dir / OBS_RECEIPT).read_text(encoding="utf-8"))
    obs_stats = check_obs_before_t0(obs_dir, t0, W)     # the last look before the driver starts

    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / "woof-rda-run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir()
    log, stamp = out_dir / "woof-rda-driver.log", run_dir / "started"
    filled = absent_species(init_nc)
    fit_init = init_nc
    if filled:
        fit_init = run_dir / "start-for-fit.nc"
        start_for_fit(init_nc, fit_init, filled)
    driver = driver_argv(rda["python"], settings, grid_nc=static, init_nc=fit_init, obs_dir=obs_dir,
                         out_dir=run_dir, t0=t0)
    argv = card_argv(driver, settings["ranks"], log, stamp)
    token = uuid.uuid4().hex
    env = _driver_env(rda["pythonpath_first"])
    env.update({TOKEN_ENV: token, "PYTHONUNBUFFERED": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    env.setdefault("OMP_NUM_THREADS", "8")
    runner = run_card or pool_runner(settings)
    start, end = obs_window(t0, W)
    receipt: dict[str, Any] = {
        "schema": "gpuwm-hex.bench-correction/v1",
        "engine": ENGINE,
        "experimental": True,
        "start_time": iso(t0),
        "obs_window": [iso(start), iso(end)],
        "observation_time": OBSERVATION_TIME,
        "settings": settings,
        "woof_rda": rda,
        "argv": argv,
        "driver_argv": driver,
        "init_in": str(init_nc),
        "species_zero_for_fit": filled,
        "static": str(static),
        "obs": {"dir": str(obs_dir), "families": obs_stats, "sources": obs_receipt.get("sources"),
                "ingest_wall_s": (obs_receipt.get("ingester") or {}).get("wall_s"),
                "prepare_wall_s": obs_wall},
        "cards_mib": cards,
    }
    usage = _OwnUsage(token)
    usage.start()
    called = time.time()
    try:
        rc = runner(argv, env)
    finally:
        returned = time.time()
        receipt["usage"] = usage.stop()
    started = _read_stamp(stamp)
    receipt["card"] = {"rc": rc, "call_wall_s": round(returned - called, 2),
                       "queue_wait_s": round(started - called, 2) if started else None,
                       "run_wall_s": round(returned - started, 2) if started else None}
    receipt["driver_log"] = str(log)
    try:
        if rc != 0 and started is None:
            raise CorrectionFailed(f"the card command never started (rc={rc}): the card queue refused or ended the job "
                                   f"(its message is on stderr); it asked for {settings['vram_mib']} MiB of "
                                   f"card memory and {settings['host_mib']} MiB of host memory")
        if rc != 0:
            raise CorrectionFailed(f"the WOOF-RDA driver failed rc={rc}: {_tail(log)}")
        driver_receipt_path = run_dir / DRIVER_RECEIPT
        analysis = run_dir / "init.nc"
        if not driver_receipt_path.is_file() or not analysis.is_file():
            raise CorrectionFailed(f"the WOOF-RDA driver ended rc=0 without its receipt or analysis: {_tail(log)}")
        driver_receipt = json.loads(driver_receipt_path.read_text(encoding="utf-8"))
        shutil.copy2(driver_receipt_path, out_dir / "woof-rda-receipt.json")
        receipt["driver"] = _driver_summary(driver_receipt)
        _check_slots(driver_receipt)
        have = init_time(analysis)
        if have != want:
            raise CorrectionRefused(f"the analysis {analysis} is at {have}, not t0 {want}")
        bad = {name: n for name, n in nonfinite_counts(analysis).items() if n}
        if bad:
            raise CorrectionFailed(f"the analysis has non-finite values: {bad}")
        if filled:   # the corrected start keeps the original's variables: the fit's own species go no further
            corrected = run_dir / "corrected.nc"
            receipt["fields_written_back"] = write_back(init_nc, analysis, corrected)
            analysis = corrected
        receipt["sha256_in"] = _sha256(init_nc)
        receipt["sha256_out"] = _sha256(analysis)
        os.replace(analysis, out_dir / "init.nc")
        for name in SIDECARS:
            if (init_dir / name).is_file():
                shutil.copy2(init_dir / name, out_dir / name)
        receipt["sidecars"] = [name for name in SIDECARS if (out_dir / name).is_file()]
    except Exception as error:
        receipt["refused" if isinstance(error, CorrectionRefused) else "failed"] = str(error)
        receipt["seconds"] = round(time.monotonic() - began, 2)
        (out_dir / FAILED_RECEIPT_NAME).write_text(json.dumps(receipt, indent=1, default=str) + "\n",
                                                   encoding="utf-8")
        raise
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    receipt["init_out"] = str(out_dir / "init.nc")
    receipt["seconds"] = round(time.monotonic() - began, 2)
    (out_dir / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    return receipt


def _check_slots(driver_receipt: Mapping[str, Any]) -> None:
    """Every assimilated observation sat at t0 (slot 0) in the driver's default slot mode.

    THE BREAKAGE THIS PREVENTS: a driver that slots observations otherwise (a changed WOOF-RDA, a flag that switched
    its time mode) would fit observations at times this module did not check.
    """
    part = driver_receipt.get("obs_partition") or {}
    if part.get("true_obs_time") or driver_receipt.get("true_obs_time"):
        raise ObsTimeRefusal("the driver ran in its true-observation-time mode; this correction needs the default")
    if int(driver_receipt.get("fgat_n_steps") or 0):
        raise ObsTimeRefusal("the driver ran an FGAT window; this correction needs the default slot mode")
    later = {slot: n for slot, n in (part.get("by_slot") or {}).items() if str(slot) != "0" and int(n)}
    if later:
        raise ObsTimeRefusal(f"the driver put observations in slots after t0: {later}")


def _driver_summary(driver_receipt: Mapping[str, Any]) -> dict[str, Any]:
    conv = driver_receipt.get("da_convergence") or {}
    history = conv.get("history") or [{}]
    first = history[0]
    write = driver_receipt.get("analysis_write") or {}
    part = driver_receipt.get("obs_partition") or {}
    return {
        "J_first": first.get("J", conv.get("J_init")),
        "Jo_first": first.get("Jo", conv.get("Jo_init")),
        "Jb_first": first.get("Jb", 0.0),
        "J_final": conv.get("J_final"),
        "Jo_final": conv.get("Jo_final"),
        "Jb_final": conv.get("Jb_final"),
        "J_drop_pct": conv.get("cost_drop_pct"),
        "Jo_drop_pct": conv.get("jo_drop_pct"),
        "iterations": conv.get("iters_completed"),
        "stopped_by_wall_guard": conv.get("stopped_by_wall_guard"),
        "fd_over_ad": (conv.get("fd_check") or {}).get("fd_over_ad"),
        "obs_first": conv.get("obs_init"),
        "obs_final": conv.get("obs_final"),
        "assimilated_scalars": part.get("total_assimilated_scalars"),
        "by_slot": part.get("by_slot"),
        "by_family": {name: row.get("assimilated_scalars") for name, row in (part.get("by_family") or {}).items()},
        "increments": write.get("increments"),
        "seam_audit_dT_k10": ((write.get("seam_audit") or {}).get("dT_k10") or {}).get("seam_to_interior_ratio"),
        "mesh": driver_receipt.get("mesh"),
        "n_steps": driver_receipt.get("n_steps"),
        "dt_s": driver_receipt.get("dt_s"),
        "window_minutes": driver_receipt.get("window_minutes"),
        "card_peak_gib": driver_receipt.get("peak_vram_gib_max"),
        "total_wall_s": driver_receipt.get("total_wall_s"),
        "worker_wall_s": conv.get("worker_wall_s"),
    }


def _default_cache() -> Path:
    from ..assets import hex_cache_root
    return Path(hex_cache_root()) / "bench-correction"


def _read_stamp(path: Path) -> float | None:
    try:
        return float(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _tail(path: Path, lines: int = 12) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return f"(no log at {path})"
    return " | ".join(line[:300] for line in text[-lines:])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


class _OwnUsage:
    """Peak card and host memory of this run's own processes (those carrying its token in their environment).

    The driver's own monitor reads the whole card, other tenants included; on a shared card that is not this run's
    need.  Host memory is the sum of resident memory over the run's processes (shared pages count once a process).
    """

    def __init__(self, token: str, interval_s: float = 1.0) -> None:
        self.marker = f"{TOKEN_ENV}={token}".encode()
        self.interval_s = interval_s
        self.own: set[int] = set()
        self.other: set[int] = set()
        self.peak_vram_mib = 0
        self.peak_rss_mib = 0.0
        self.samples = 0
        self.card_readings = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        if Path("/proc").is_dir():
            self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        return {"peak_vram_mib_own": self.peak_vram_mib, "peak_host_rss_mib_own": round(self.peak_rss_mib, 1),
                "samples": self.samples, "card_readings": self.card_readings}

    def _pids(self) -> set[int]:
        alive = set()
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            alive.add(pid)
            if pid in self.own or pid in self.other:
                continue
            try:
                with open(f"/proc/{pid}/environ", "rb") as source:
                    environ = source.read()
            except OSError:
                self.other.add(pid)
                continue
            (self.own if self.marker in environ.split(b"\0") else self.other).add(pid)
        self.own &= alive
        self.other &= alive
        return set(self.own)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                own = self._pids()
                rss = 0.0
                for pid in own:
                    try:
                        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as source:
                            for line in source:
                                if line.startswith("VmRSS:"):
                                    rss += float(line.split()[1]) / 1024.0
                                    break
                    except OSError:
                        pass
                self.peak_rss_mib = max(self.peak_rss_mib, rss)
                if own:
                    done = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                           "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                          timeout=10)
                    used = 0
                    for line in done.stdout.splitlines():
                        parts = [part.strip() for part in line.split(",")]
                        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[0]) in own:
                            used += int(parts[1])
                    self.card_readings += 1
                    self.peak_vram_mib = max(self.peak_vram_mib, used)
                self.samples += 1
            except Exception:   # a sampler never stops the run it watches
                pass
            self._stop.wait(self.interval_s)

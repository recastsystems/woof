"""Lossless parent columns for a stationary offline nest.

The same full history frame still starts the child. Only time-varying
donors for the four SINT windows travel at high cadence. Each snapshot
is separately compressed and indexed, so a later start needs no replay.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time
import zlib

import numpy as np


_ENV = "WOOF_CHILD_STRIPS"
_CLEANUP = ContextVar("strip_cleanup", default=None)
_MAGIC = b"GPUWMPS1"
_TRAILER = struct.Struct("<Q32s8s")
_SIDES = (("west", "east"), ("south", "north"))


def add_strip_arguments(parser):
    from woof.cli_numbers import positive_int

    parser.add_argument("--child-strip", action="append", metavar="I,J,NX,NY,RATIO[,WIDTH]",
                        help="save a perimeter strip for an offline child. --met-em "
                        "writes for active direct nests by default. Use off to disable. "
                        "Use one-based parent starts and child mass-cell counts, 'namelist' "
                        "for direct children of d01, or a separate namelist.input path. "
                        "Repeat for siblings.")
    parser.add_argument("--strip-point", action="append", metavar="LAT,LON,NX,NY,RATIO",
                        help="save a strip centred like downscale --point with a fixed --child-size")
    parser.add_argument("--strip-steps", type=positive_int,
                        help="write every N parent steps (default fits the remaining "
                        "forecast in intervals up to 60 s, minimum one step; on a variable "
                        "clock N counts the configured step)")
    parser.add_argument("--strip-child-dt", metavar="SECONDS",
                        help="align the strip to an independent child step "
                        "(decimal or fraction, e.g. 4/3)")
    parser.add_argument("--strip-start-seconds", type=int,
                        help="start strip output this many seconds after the parent starts")


def _namelist_boxes(path, *, active_only=False):
    from woof.fortran_namelist import parse_namelist

    data = parse_namelist(path)
    domains = data.get("domains", {})
    times = data.get("time_control", {})

    def start(i):
        values = []
        for unit in ("year", "month", "day", "hour", "minute", "second"):
            items = times.get("start_" + unit, ())
            if not items and unit in ("minute", "second"):
                values.append(0)
            else:
                values.append(int(items[i] if i < len(items) else items[0]))
        return datetime(*values)

    parents = domains.get("parent_id", ())
    if active_only:
        # A single-domain template often retains unused columns for d02.
        parents = parents[:int(domains.get("max_dom", [1])[0])]
    for i, parent in enumerate(parents):
        if i and parent == 1:
            box = [int(domains[key][i]) for key in (
                "i_parent_start", "j_parent_start", "e_we", "e_sn", "parent_grid_ratio")]
            box[2] -= 1
            box[3] -= 1
            try:
                delay = int((start(i) - start(0)).total_seconds())
            except IndexError:
                delay = 0
            yield box, delay


@contextmanager
def strip_scope(args):
    """Join readers and flush complete snapshots even on a stopped run."""
    with ExitStack() as stack:
        token = _CLEANUP.set(stack)
        stack.callback(_CLEANUP.reset, token)
        with _declarations(args):
            yield


@contextmanager
def _declarations(args):
    """Propagate declarations to supervised workers and restore the caller's CLI scope."""
    boxes = []
    requests = getattr(args, "child_strip", None) or []
    point_requests = getattr(args, "strip_point", None) or []
    steps = getattr(args, "strip_steps", None)
    child_dt = getattr(args, "strip_child_dt", None)
    if child_dt is not None:
        try:
            child_dt = str(_fraction(child_dt))
            if Fraction(child_dt) <= 0:
                raise ValueError
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError("--strip-child-dt needs a positive child step in seconds") from error
    delay = getattr(args, "strip_start_seconds", None)
    configured = steps is not None or delay is not None or child_dt is not None
    if "off" in requests:
        if requests != ["off"] or point_requests or configured:
            raise ValueError("--child-strip off cannot be combined with strip output options")
        yield
        return
    met = getattr(args, "met_em", None)
    automatic = False
    if (not requests and not point_requests and met and _ENV not in os.environ
            and getattr(args, "command", None) in ("run", "go")
            and not getattr(args, "restart_from", None)):
        path = Path(met) / "namelist.input"
        if path.is_file():
            try:
                boxes = list(_namelist_boxes(path, active_only=True))
            except (ValueError, TypeError, KeyError, IndexError):
                # Let the met_em importer diagnose malformed domain inputs.
                boxes = []
            automatic = bool(boxes) and not configured
    for arg in requests:
        if arg == "namelist" or "," not in arg:
            path = Path(arg)
            if arg == "namelist":
                directory = getattr(args, "met_em", None) or getattr(args, "wrfinput", None)
                config = getattr(args, "config", None)
                if not directory and config and Path(config).is_dir():
                    directory = config
                if not directory:
                    raise ValueError("--child-strip namelist needs a WRF directory or --met-em")
                path = Path(directory) / "namelist.input"
            try:
                declared = list(_namelist_boxes(path))
            except (KeyError, IndexError, OSError) as error:
                raise ValueError(f"invalid --child-strip namelist {path}: {error}") from error
            if not declared:
                raise ValueError("namelist.input has no direct child of d01. "
                                 "Pass --child-strip I,J,NX,NY,RATIO instead.")
            boxes.extend(declared)
        else:
            box = list(map(int, arg.split(",")))
            if len(box) not in (5, 6) or min(box) < 1:
                raise ValueError("--child-strip needs positive I,J,NX,NY,RATIO[,WIDTH]")
            boxes.append((box, 0))
    points = []
    for arg in point_requests:
        lat, lon, nx, ny, ratio = arg.split(",")
        point = (float(lat), float(lon), int(nx), int(ny), int(ratio))
        if not -90 <= point[0] <= 90 or not math.isfinite(point[1]) or min(point[2:]) < 1:
            raise ValueError("invalid --strip-point LAT,LON,NX,NY,RATIO")
        points.append(point)
    if not boxes and not points:
        if configured:
            raise ValueError("declare --child-strip or --strip-point for strip output")
        yield
        return
    if getattr(args, "follow", None):
        raise ValueError("a moving parent cannot write a fixed-grid strip")
    previous = os.environ.get(_ENV)
    os.environ[_ENV] = json.dumps(dict(boxes=boxes, points=points, steps=steps, delay=delay,
                                      automatic=automatic, child_dt=child_dt), allow_nan=False)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_ENV, None)
        else:
            os.environ[_ENV] = previous


def _fraction(value):
    return value if isinstance(value, Fraction) else Fraction(value).limit_denominator(1_000_000)


def _coordinates(placement, width):
    """Union the exact +/-2 donor rectangles for both SINT conventions.

    Coupling at a parent U/V face reads the mass point on either side.
    Include those neighbours, including at the outside of the SINT halo.
    """
    ny, nx = placement.parent_ny, placement.parent_nx
    masks = {s: np.zeros((ny + (s == "y"), nx + (s == "x")), bool)
             for s in ("", "x", "y")}
    if width < 1 or width > min(placement.child_nx, placement.child_ny):
        raise ValueError("invalid child strip width")
    for stagger, mask in masks.items():
        reg = placement.registration(stagger, wrapper="interp")
        for axis in (0, 1):
            for end in (slice(width), slice(-width, None)):
                i = reg.ci[end] if axis == 0 else reg.ci
                j = reg.cj[end] if axis == 1 else reg.cj
                mask[j.min()-2:j.max()+3, i.min()-2:i.max()+3] = True
    masks[""] |= (masks["x"][:, :-1] | masks["x"][:, 1:] |
                  masks["y"][:-1, :] | masks["y"][1:, :])
    return {s: np.flatnonzero(mask).astype(np.int32) for s, mask in masks.items()}


def _inventory(mp, moist):
    from woof.offline_child import _scheme_wrf_to_state, _transported_source_fields

    inverse = {name: wrf for wrf, name in _scheme_wrf_to_state(mp).items()}
    return (("T", "U", "V", "W", "PH", "MU", "P") + (("THM",) if moist else ())
            + tuple(inverse[name] for name in _transported_source_fields(mp)))


def _layout(names, coords, nz):
    offset = 0
    for name in names:
        stagger = {"U": "x", "V": "y"}.get(name, "")
        levels = 1 if name == "MU" else nz + (name in ("W", "PH"))
        end = offset + levels * len(coords[stagger])
        yield name, stagger, levels, slice(offset, end)
        offset = end


def _basename(placement):
    p = placement
    return (f"perimeter-{p.i_parent_start}-{p.j_parent_start}-"
            f"{p.child_nx}-{p.child_ny}-r{p.parent_grid_ratio}.gstrip")


def _encode(array):
    # Byte shuffle keeps adjacent exponents together. Both codecs are
    # lossless. Python before 3.14 has only the deflate codec built in.
    shuffled = array.view("u1").reshape(-1, 4).T.copy()
    try:
        from compression import zstd
    except ImportError:
        return b"d" + zlib.compress(shuffled, 1)
    return b"z" + zstd.compress(shuffled, level=2)


def _decode(payload, count):
    if payload[:1] == b"z":
        try:
            from compression import zstd
        except ImportError:
            raise ValueError("this zstd parent strip needs Python 3.14 or later") from None
        raw = zstd.decompress(payload[1:])
    elif payload[:1] == b"d":
        raw = zlib.decompress(payload[1:])
    else:
        raise ValueError("unknown parent strip compression")
    if len(raw) != count * 4:
        raise ValueError("wrong parent strip record length")
    return np.frombuffer(raw, "u1").reshape(4, count).T.copy().view("<f4").ravel()


# A growing file has a checksummed description followed by independent
# (step, length, digest, payload) records. A short tail is never indexed.
# Seal to the original contiguous payload format by atomic replacement.
_LIVE = b"GPUWMP02"
_PREFIX = struct.Struct("<8sI32s")
_RECORD = struct.Struct("<QQ32s")


def _step(header):
    return Fraction(header["step_num"], header["step_den"])


def _read_live(stream):
    stream.seek(0)
    prefix = stream.read(_PREFIX.size)
    if len(prefix) != _PREFIX.size:
        raise ValueError("incomplete parent strip header")
    magic, length, digest = _PREFIX.unpack(prefix)
    if magic != _LIVE or length > 64 << 10:
        raise ValueError("invalid parent strip header")
    data = stream.read(length)
    if len(data) != length or hashlib.sha256(data).digest() != digest:
        raise ValueError("damaged parent strip header")
    header = json.loads(data)
    offset = stream.tell()
    end = stream.seek(0, 2)
    index = []
    while offset + _RECORD.size <= end:
        stream.seek(offset)
        step, length, digest = _RECORD.unpack(stream.read(_RECORD.size))
        pos = stream.tell()
        if not length:
            raise ValueError("empty parent strip record")
        if pos + length > end:
            break
        index.append([step, pos, length, digest.hex()])
        offset = pos + length
    header.update(index=index, live=True, complete_bytes=offset)
    return header


def _payload(stream, entry):
    step, pos, length, digest = entry
    stream.seek(pos)
    data = stream.read(length)
    if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{stream.name} corrupt parent strip record at step {step}")
    return data


def _begin_live(stream, header):
    data = json.dumps(header, separators=(",", ":")).encode()
    stream.write(_PREFIX.pack(_LIVE, len(data), hashlib.sha256(data).digest()))
    stream.write(data)
    stream.flush()


def _append_live(stream, step, payload):
    digest = hashlib.sha256(payload).digest()
    stream.write(_RECORD.pack(step, len(payload), digest))
    offset = stream.tell()
    stream.write(payload)
    stream.flush()
    return [step, offset, len(payload), digest.hex()]


def _convert(path, header, *, seal):
    """Keep the source readable even if the process dies during publication."""
    from tempfile import NamedTemporaryFile

    meta = {k: v for k, v in header.items()
            if k not in ("index", "live", "complete_bytes")}
    index = []
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                            suffix=".part", delete=False) as dest:
        temp = Path(dest.name)
        try:
            with path.open("rb") as src:
                if not seal:
                    _begin_live(dest, meta)
                for entry in header["index"]:
                    payload = _payload(src, entry)
                    if seal:
                        index.append([entry[0], dest.tell(), len(payload), entry[3]])
                        dest.write(payload)
                    else:
                        index.append(_append_live(dest, entry[0], payload))
            if seal:
                # For an integral clock the original format already stores
                # the exact rational as interval / (step[1] - step[0]).
                # Preserve its bytes when there is no independent child dt.
                if meta["step_den"] == 1 and "child_step" not in meta:
                    for key in ("step_num", "step_den", "stride"):
                        meta.pop(key)
                data = json.dumps(dict(meta, index=index), separators=(",", ":")).encode()
                dest.write(data)
                dest.write(_TRAILER.pack(len(data), hashlib.sha256(data).digest(), _MAGIC))
            dest.close()
            temp.replace(path)
        except BaseException:
            dest.close()
            temp.unlink(missing_ok=True)
            raise
    return index


def _resume_index(path, expected, step):
    """Read-only admission. Never truncate a disputed archive.

    Records are flushed more often than checkpoints, so a parent killed
    between them leaves records past the restart step. Every record up to
    the restart step must be present, in sequence and intact. Later ones
    are left out of the returned index and are written again by the run.
    Returns the header as found and the header to resume from.
    """
    first = int(expected["delay"] / _step(expected))
    if not path.exists():
        if step >= first:
            raise ValueError(
                f"cannot resume parent strip {path}: missing matching child box; the strip "
                "began before this checkpoint, so the run continues with --restart in its "
                "own --outdir, where the strip is kept")
        return None
    try:
        saved = _header(path)
        for key, label in (("placement", "child box"), ("width", "width"),
                           ("nz", "levels"), ("mp", "microphysics"), ("moist", "moisture"),
                           ("origin", "origin"), ("delay", "start time"),
                           ("step_num", "exact parent step"), ("step_den", "exact parent step"),
                           ("stride", "cadence"), ("interval", "cadence"),
                           ("child_step", "child step")):
            if saved.get(key) != expected.get(key):
                raise ValueError(f"{label} mismatch ({key} {saved.get(key)} vs {expected.get(key)})")
        index = saved["index"]
        stride = expected["stride"]
        # _header has already checked that the steps run first, first + stride, ...
        keep = 0 if step < first else (step - first) // stride + 1
        if len(index) < keep:
            last = index[-1][0] if index else first - stride
            due = first + (keep - 1) * stride
            raise ValueError(f"last record at step {last}, expected {due} for restart step {step}")
        with path.open("rb") as stream:
            for entry in index[:keep]:
                _payload(stream, entry)
        resumed = dict(saved, index=index[:keep])
        if saved.get("live") and keep < len(index):
            # Cut at the header of the first record past the restart step.
            resumed["complete_bytes"] = index[keep][1] - _RECORD.size
        return saved, resumed
    except (KeyError, TypeError, ArithmeticError, ValueError, OSError) as exc:
        raise ValueError(f"cannot resume parent strip {path}: {exc}") from exc


class _Writer:
    """One bounded readback queue. Each complete record is independently readable."""

    def __init__(self, directory, cfg, placement, width, start, delay, stride, *,
                 resume_step=None, child_dt=None, variable_dt=None):
        dt = _fraction(cfg.dt) if variable_dt is None else variable_dt
        if delay < 0 or delay / dt % 1:
            raise ValueError("strip start must fall on a nonnegative parent step")
        self.first = int(delay / dt)
        self.stride = stride
        self.path = Path(directory) / _basename(placement)
        self.coords = _coordinates(placement, width)
        self.header = dict(placement=asdict(placement), width=width, nz=int(cfg.nz),
                           mp=int(cfg.mp_physics), moist=int(cfg.use_theta_m),
                           origin=start.isoformat(), delay=delay, interval=str(dt * stride),
                           step_num=dt.numerator, step_den=dt.denominator, stride=stride)
        if variable_dt is not None:
            # Uniform records off a varying step: the clock counted here is
            # the archive's own, not the parent's (see StripOutput.end_step).
            self.header["clock"] = "variable"
        if child_dt is not None and child_dt != dt / placement.parent_grid_ratio:
            self.header["child_step"] = str(child_dt)
        admitted = (None if resume_step is None else
                    _resume_index(self.path, self.header, resume_step))
        # found: the file as reviewed. previous: the part kept for the resume.
        self.found, self.previous = admitted or (None, None)
        self.index = [] if self.previous is None else self.previous["index"].copy()
        self.next_step = self.first + len(self.index) * stride
        self.layout = list(_layout(_inventory(cfg.mp_physics, cfg.use_theta_m),
                                   self.coords, cfg.nz))
        self.device_indices = None
        self.stream = None
        self.claim = None
        self.pool = None
        self.pending = []
        self.held = None
        if _CLEANUP.get() is not None:
            _CLEANUP.get().callback(self.close, False)

    def due(self, step):
        return step >= self.first and (step - self.first) % self.stride == 0

    def gather(self, fields):
        """This box's donor columns, packed where the fields are."""
        if isinstance(fields["T"], np.ndarray):
            xp = np
        else:
            import cupy as xp

        if xp is not np and self.device_indices is None:
            self.device_indices = {s: xp.asarray(indices) for s, indices in self.coords.items()}
        indices = self.coords if xp is np else self.device_indices
        record = xp.empty(self.layout[-1][-1].stop, xp.float32)
        for name, stagger, levels, span in self.layout:
            field = fields[name].reshape(levels, -1)
            xp.take(field, indices[stagger], axis=1,
                    out=record[span].reshape(levels, -1))
        return record

    def capture(self, fields, step):
        self.submit(self.gather(fields), step)

    def submit(self, record, step):
        if isinstance(record, np.ndarray):
            xp = np
        else:
            import cupy as xp

        if step != self.next_step:
            raise ValueError(f"parent strip {self.path} expected step {self.next_step}, got {step}")
        if self.stream is None:
            self._open()
        self.next_step += self.stride
        if len(self.pending) >= 2:
            self.pending.pop(0).result()
        host, ready = record, None
        if xp is not np:
            host = np.frombuffer(xp.cuda.alloc_pinned_memory(record.nbytes), "<f4",
                                 count=record.size)
            record.get(out=host, blocking=False)
            ready = xp.cuda.Event(disable_timing=True)
            ready.record()
        self.pending.append(self.pool.submit(self._write, ready, host, step))

    def claim_output(self):
        # Restart segments have separate directory leases but share this
        # archive. Never let two resumptions truncate or interleave it.
        from woof.output_claim import acquire_output
        self.claim = acquire_output(self.path, prepare=lambda: self.path)
        try:
            if self.previous is None:
                if self.path.exists() or self.path.is_symlink():
                    raise ValueError(f"parent strip already exists: {self.path}")
            elif self.path.is_symlink() or _header(self.path) != self.found:
                raise ValueError(f"parent strip changed since restart review: {self.path}")
        except BaseException:
            self.claim.close()
            raise

    def checkpoint(self):
        self.flush()
        return dict(first=self.first, stride=self.stride, width=self.header["width"],
                    last=self.index[-1][0] if self.index else None,
                    sha256=self.index[-1][3] if self.index else None)

    def _open(self):
        if self.claim is None:
            self.claim_output()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.previous is None:
            self.stream = self.path.open("xb")
            _begin_live(self.stream, self.header)
        else:
            if not self.previous.get("live"):
                self.index = _convert(self.path, self.previous, seal=False)
            self.stream = self.path.open("r+b")
            # Discard records past the restart step and an incomplete final
            # write. Admission verified every record that is kept.
            if self.previous.get("live"):
                self.stream.truncate(self.previous["complete_bytes"])
            self.stream.seek(0, 2)
        self.pool = ThreadPoolExecutor(max_workers=1)

    def _write(self, ready, host, step):
        if ready is not None:
            ready.synchronize()
        if not np.isfinite(host).all():
            raise ValueError(f"non-finite parent strip at step {step}")
        self.index.append(_append_live(self.stream, step, _encode(host)))

    def flush(self):
        while self.pending:
            self.pending.pop(0).result()

    def close(self, success):
        try:
            self._finish(success)
        finally:
            if self.claim is not None:
                self.claim.close()

    def _finish(self, success):
        if self.stream is not None:
            if self.stream.closed:
                return
            with self.stream:
                if self.pool is not None:
                    self.pool.shutdown(wait=True)
                    self.flush()
        if not success:
            return
        if len(self.index) < 2:
            raise ValueError("parent strip did not capture two snapshots")
        if self.stream is not None or self.previous.get("live"):
            _convert(self.path, dict(self.header, index=self.index), seal=True)
        print(f"Parent strip {self.path.name} saved {len(self.index)} snapshots "
              f"every {self.header['interval']} s, {self.path.stat().st_size} bytes.", flush=True)


def _variable_interval(cfg, delay, steps):
    """Record spacing on a variable clock, in seconds.

    ``--strip-steps`` counts the configured step. The default is the largest
    part of a minute that meets every history time and the end of the run, so
    a child can start at any history and run to the end.
    """
    if steps is not None:
        return steps * _fraction(cfg.dt)
    span = _fraction(cfg.run_seconds) - delay
    marks = [_fraction(value) for value in (getattr(cfg, "output_interval_s", 0) or 0, delay)]
    for seconds in (60, 30, 20, 15, 12, 10):
        if seconds < span and not any(value % seconds for value in (span, *marks)):
            return Fraction(seconds)
    return Fraction(60) if span > 60 else span


class StripOutput:
    def __init__(self, request, directory, cfg, start, latlon, *, resume_step=None, review=False,
                 variable=False, resume_seconds=None):
        from woof.offline_child import OfflineChildPlacement
        from woof.downscale import _centered_placement, _fractional_parent_index

        declarations = list(request["boxes"])
        for lat, lon, nx, ny, ratio in request["points"]:
            # The same position downscale --point centres on.
            j, i = _fractional_parent_index(*latlon(), lat, lon)
            p = _centered_placement(dict(nx=cfg.nx, ny=cfg.ny), i0=i, j0=j,
                                    child_nx=nx, child_ny=ny, ratio=ratio)
            declarations.append(((p.i_parent_start, p.j_parent_start, nx, ny, ratio), 0))
        self.writers = {}
        self.step_start = None
        for box, delay in declarations:
            i, j, nx, ny, ratio, *width = box
            p = OfflineChildPlacement(cfg.nx, cfg.ny, nx, ny, ratio, i, j)
            if request["delay"] is not None:
                delay = request["delay"]
            dt = _fraction(cfg.dt)
            every = None
            if variable:
                if delay < 0 or delay >= cfg.run_seconds:
                    raise ValueError("strip start is outside the parent forecast")
                every = _variable_interval(cfg, delay, request["steps"])
                # The archive's own lattice: a record every ``every`` seconds.
                dt = Fraction(1, every.denominator)
                resume_step = None if resume_seconds is None else resume_seconds // dt
            child_dt = (Fraction(request["child_dt"]) if request.get("child_dt")
                        else dt if variable else dt / ratio)
            # The denominator is the smallest parent-step count that
            # lands exactly on this child clock.
            multiple = (dt / child_dt).denominator
            if delay < 0 or delay % dt:
                raise ValueError("strip start must fall on a nonnegative parent step")
            steps = round((_fraction(cfg.run_seconds) - delay) / dt)
            if steps <= 0:
                raise ValueError("strip start is outside the parent forecast")
            stride = every.numerator if variable else request["steps"]
            if stride is None:
                # The archive is uniform and must include the last step.
                limit = min(steps, max(1, 60 // dt))
                stride = limit - limit % multiple
                while stride and steps % stride:
                    stride -= multiple
            if stride <= 0 or stride % multiple:
                raise ValueError("strip cadence must span whole child steps. "
                                 "Check --strip-child-dt, --strip-steps and the remaining duration.")
            if steps < stride:
                raise ValueError("strip needs at least two records within the parent forecast")
            if p in self.writers:
                raise ValueError(f"duplicate parent strip for {_basename(p)}")
            writer = _Writer(directory, cfg, p, width[0] if width else max(5, 2 * ratio + 1),
                             start, delay, stride, resume_step=resume_step,
                             variable_dt=dt if variable else None,
                             child_dt=(child_dt if not variable or request.get("child_dt")
                                       else None))
            self.writers[p] = writer
            saved = request.get("checkpoint")
            if saved is not None:
                record = saved.get(writer.path.name)
                if record is None:
                    raise ValueError(f"parent strip {writer.path}: child box differs from restart")
                if writer.checkpoint() != record:
                    raise ValueError(f"parent strip {writer.path}: cadence, width, start or last "
                                     "record checksum differs from restart")
            if not review and variable:
                print(f"Parent strip {_basename(p)} every {every} s starting at +{delay} s, "
                      "read between the two parent steps around each time.", flush=True)
            elif not review:
                print(f"Parent strip {_basename(p)} every {stride} parent steps "
                      f"({dt * stride} s) starting at +{delay} s.", flush=True)
        if not review:
            with ExitStack() as claims:
                for writer in self.writers.values():
                    writer.claim_output()
                    claims.callback(writer.claim.close)
                claims.pop_all()  # Each writer now holds its lease through sealing.

    def capture(self, step, state, stepper):
        due = [writer for writer in self.writers.values()
               if writer.due(step) and step >= writer.next_step]
        if due:
            fields = self._fields(state, stepper)
            for writer in due:
                writer.capture(fields, step)

    @staticmethod
    def _fields(state, stepper):
        from woof.core.streamed_state import CanonicalStoreState
        from woof.core.streaming import refresh_streamed_state
        from woof.io.wrfout import _device_state_frame

        if isinstance(state, CanonicalStoreState):
            # The device snapshot has been released. Gather the store's
            # host views synchronously before the next sweep changes them.
            return stepper.history_fields()
        refresh_streamed_state(stepper, state)
        return _device_state_frame(state)

    def begin_step(self, clock, state, stepper):
        """Hold the donor columns a record inside this parent step needs."""
        start = self.step_start = Fraction(clock.ticks, clock.tick_den)
        end = Fraction(clock.ticks + clock.step_ticks, clock.tick_den)
        due = [writer for writer in self.writers.values()
               if start < writer.next_step * _step(writer.header) < end]
        if due:
            fields = self._fields(state, stepper)
            for writer in due:
                writer.held = (start, writer.gather(fields))

    def end_step(self, clock, state, stepper):
        """Write every record time this parent step reached.

        A live nest is forced along the straight line between two parent
        steps, so the record at a time between them is that line's value. A
        time the parent landed on takes the parent's own words, which is how
        a child still starts from a history frame exactly.
        """
        start, end = self.step_start, Fraction(clock.ticks, clock.tick_den)
        due = [writer for writer in self.writers.values()
               if writer.next_step * _step(writer.header) <= end]
        if not due:
            return
        fields = self._fields(state, stepper)
        for writer in due:
            record = writer.gather(fields)
            step = _step(writer.header)
            while writer.next_step * step <= end:
                at = writer.next_step * step
                if at == end:
                    writer.submit(record, writer.next_step)
                    continue
                if writer.held is None or writer.held[0] != start:
                    raise ValueError(f"parent strip {writer.path} has no parent state "
                                     f"before {float(at):g} s")
                weight = np.float32(float((at - start) / (end - start)))
                writer.submit(writer.held[1] * (np.float32(1) - weight) + record * weight,
                              writer.next_step)
            writer.held = None

    def checkpoint(self):
        return {writer.path.name: writer.checkpoint() for writer in self.writers.values()}

    def flush(self):
        for writer in self.writers.values():
            writer.flush()

    def close(self, success=True):
        with ExitStack() as stack:
            for writer in self.writers.values():
                stack.callback(writer.close, success)


def strip_output(directory, cfg, start, latlon, *, resume_step=None, review=False,
                 restart_path=None, variable=False, resume_seconds=None):
    if _ENV not in os.environ:
        return None
    request = json.loads(os.environ[_ENV])
    if restart_path is not None:
        from woof.io.restart import read_restart_header
        checkpoint = read_restart_header(restart_path)
        request["checkpoint"] = checkpoint.get("parent_strips")
        if "step_num" in checkpoint and _step(checkpoint) != _fraction(cfg.dt):
            raise ValueError(f"parent strip exact parent step mismatch: "
                             f"restart {_step(checkpoint)} s vs {cfg.dt} s")
    if request.get("automatic"):
        # A shortened parent may finish before the declared child starts.
        request["boxes"] = [(box, delay) for box, delay in request["boxes"]
                            if 0 <= delay < cfg.run_seconds]
        if not request["boxes"]:
            return None
    return StripOutput(request, request.get("directory", directory), cfg, start, latlon,
                       resume_step=resume_step, review=review,
                       variable=variable, resume_seconds=resume_seconds)


def tree_strips(model, directory, adaptive):
    if _ENV not in os.environ:
        return None
    root = model.root
    # The physics step in run.dt is rounded to FP32. Only the schedule
    # knows that, for example, step 30 is exactly 144 seconds after start.
    clock = model.schedule.clock
    cfg = replace(root.cfg.run, dt=clock.dt_exact(root.cfg.grid_id))
    resumed = getattr(model, "_resumed", False)
    if adaptive is not None:
        return strip_output(
            Path(directory) / "wrfout", cfg, clock.start_time, root.grid.latlon_mass,
            variable=True, resume_seconds=(Fraction(root.clock.ticks, root.clock.tick_den)
                                           if resumed else None))
    resume = root.clock.step_count if resumed else None
    return strip_output(Path(directory) / "wrfout", cfg, clock.start_time,
                        root.grid.latlon_mass, resume_step=resume)


@dataclass(frozen=True)
class ParentStrip:
    path: Path
    header: dict
    first: int
    count: int
    interval: Fraction

    @property
    def through(self):
        return _through(self.header)

    def receipt(self):
        return dict(path=str(self.path), bytes=self.path.stat().st_size,
                    interval_seconds=float(self.interval), width=self.header["width"],
                    first_record=self.first, records=self.count + 1,
                    through=self.through, step_num=self.header["step_num"],
                    step_den=self.header["step_den"],
                    interpolation="linear", hold=False)

    def verify_records(self):
        """Allow growth or sealing but verify the exact snapshots used."""
        with self.path.open("rb") as stream:
            header = (_read_live(stream) if stream.read(len(_LIVE)) == _LIVE
                      else _sealed_header(stream))
            for number in range(self.first, self.first + self.count + 1):
                if number >= len(header["index"]):
                    raise ValueError(f"{self.path} lost parent strip record {number}")
                entry = header["index"][number]
                if entry[3] != self.header["index"][number][3]:
                    raise ValueError(f"{self.path} changed parent strip record {number}")
                _payload(stream, entry)

    def record(self, i, size):
        number = self.first + i
        entry = self.header["index"][number]
        with self.path.open("rb") as stream:
            if self.header.get("live") and stream.read(len(_LIVE)) != _LIVE:
                # The producer sealed the file since admission. Contents
                # are pinned by digest even if their offsets have changed.
                saved = _sealed_header(stream)["index"][number]
                if saved[3] != entry[3]:
                    raise ValueError(f"{self.path} changed parent strip record {number}")
                entry = saved
            return _decode(_payload(stream, entry), size)


def _header(path):
    with path.open("rb") as stream:
        if stream.read(len(_LIVE)) == _LIVE:
            header = _read_live(stream)
        else:
            header = _sealed_header(stream)
    index = header["index"]
    interval = Fraction(header["interval"])
    if "stride" not in header:
        # The v1 index stores integer model steps. No floating-point dt
        # (in particular no kernel dt from a checkpoint) enters this ratio.
        if len(index) < 2 or index[1][0] <= index[0][0]:
            raise ValueError("missing parent strip cadence")
        stride = index[1][0] - index[0][0]
        dt = interval / stride
        header.update(step_num=dt.numerator, step_den=dt.denominator, stride=stride)
    dt = _step(header)
    stride = header["stride"]
    if dt <= 0 or stride <= 0 or dt * stride != interval or header["delay"] % dt:
        raise ValueError("invalid parent strip step or cadence")
    first = int(header["delay"] / dt)
    if any(row[0] != first + i * stride for i, row in enumerate(index)):
        raise ValueError("irregular parent strip index")
    return header


def _sealed_header(stream):
    end = stream.seek(0, 2) - _TRAILER.size
    if end < 0:
        raise ValueError("missing parent strip index")
    stream.seek(end)
    n, digest, magic = _TRAILER.unpack(stream.read())
    if magic != _MAGIC or n > min(end, 64 << 20):
        raise ValueError("invalid parent strip index")
    stream.seek(end - n)
    data = stream.read(n)
    if hashlib.sha256(data).digest() != digest:
        raise ValueError("damaged parent strip index")
    header = json.loads(data)
    offset = 0
    for _, pos, size, _ in header["index"]:
        if offset != pos or size < 1:
            raise ValueError("invalid parent strip record offset")
        offset += size
    if offset != end - n:
        raise ValueError("truncated parent strip")
    return header


def review_strip_restart(experiment, directory, restart, run_seconds):
    """Reject a mismatched fixed box before reserving a card or preparing metgrid."""
    if _ENV not in os.environ or restart is None:
        return
    from woof.io.restart import read_restart_header
    from woof.filesystem_paths import io_path

    request = json.loads(os.environ[_ENV])
    # Checkpoint replay gets a fresh segment-NNN for ordinary output.
    # Keep the strip beside the original initial history across segments.
    request["directory"] = str(io_path(Path(directory).resolve()) / "wrfout")
    root = experiment.domains[0]
    dt = experiment.dt_exact(root.grid_id)
    checkpoint = read_restart_header(Path(restart))
    request["checkpoint"] = checkpoint.get("parent_strips")
    os.environ[_ENV] = json.dumps(request)
    variable = bool(root.run.use_adaptive_time_step)
    if not variable and "step_num" in checkpoint and _step(checkpoint) != dt:
        raise ValueError(f"parent strip exact parent step mismatch: "
                         f"restart {_step(checkpoint)} s vs {dt} s")
    elapsed = Fraction(checkpoint["elapsed_ticks"], checkpoint["tick_den"])
    if not variable and elapsed % dt:
        raise ValueError(f"parent strip restart at {elapsed} s is off the {dt} s clock")
    cfg = replace(root.run, dt=dt, run_seconds=run_seconds or experiment.run_seconds,
                  nz=checkpoint["config"]["nz"])

    def latlon():
        from woof.downscale import _parent_geometry
        frame = next(Path(request["directory"]).glob("wrfout_d01_*"), None)
        if frame is None:
            raise ValueError("parent strip restart needs a d01 history to verify --strip-point")
        grid = _parent_geometry(frame)
        return grid["xlat"], grid["xlong"]

    strip_output(Path(request["directory"]), cfg, experiment.start_time, latlon,
                 resume_step=None if variable else int(elapsed / dt), review=True,
                 variable=variable, resume_seconds=elapsed if variable else None)


def strip_candidate(choice, contract, placement):
    if choice == "off":
        return None
    if choice == "auto":
        path = contract.frames[0].path.parent / _basename(placement)
        return path if path.exists() else None
    return Path(choice).resolve()


def _point_offset(start, span, position):
    """Child centre minus the point, in parent cells, along one axis.

    ``position`` is the point's 0-based parent mass coordinate.  A child
    ``span`` parent cells wide whose corner is the parent's staggered point
    ``start`` (WPS: ``parent_ll_x = real(i_parent_start)``) is centred at
    1-based mass coordinate ``start - 1/2 + span/2``.
    """
    return (start - 0.5 + span / 2.0) - (position + 1.0)


def serves_point(placement, position):
    """Whether the point lies in the child's central parent cell(s).

    One cell for an odd span, whose centre is a parent mass point; the two
    cells either side of the centre edge for an even span.  Every rounding
    of "centre the child on this point" lands here: WPS's nearest edge or
    mass point, either side of an exact tie, and the 3.0.15 rule, which
    centred an even span on the high edge of the point's nearest cell.  A
    child one more cell away is centred somewhere else.
    """
    from woof.downscale import PLACEMENT_TIE_CELLS

    j, i = position
    ratio = placement.parent_grid_ratio
    for start, cells, where in ((placement.i_parent_start, placement.child_nx, i),
                                (placement.j_parent_start, placement.child_ny, j)):
        span = cells // ratio
        reach = (1.0 if span % 2 == 0 else 0.5) + PLACEMENT_TIE_CELLS
        if abs(_point_offset(start, span, where)) > reach:
            return False
    return True


def point_strip_placement(choice, contract, placement, position, *, point):
    """The placement a ``--point`` child runs at when a parent strip is given.

    ``placement`` is the one the point gives on its own.  A strip written
    for the same parent grid, child size and ratio at another start whose
    central parent cells hold the point (:func:`serves_point`) was written
    for this point under another rounding -- an outside runner's WPS
    origin, or 3.0.15's own ``--strip-point``.  The child then takes the
    strip's placement, so its terrain, surface and boundaries all come
    from one place, and the door says so.  Any other strip is left to
    :func:`select_strip`, which refuses it and names what differs.
    """
    from woof.offline_child import OfflineChildContractError, OfflineChildPlacement

    if choice == "off":
        return placement
    want = asdict(placement)
    if choice == "auto":
        directory = contract.frames[0].path.parent
        if (directory / _basename(placement)).exists():
            return placement
        options = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == dj == 0:
                    continue
                try:
                    other = replace(placement,
                                    i_parent_start=placement.i_parent_start + di,
                                    j_parent_start=placement.j_parent_start + dj)
                except (ValueError, OfflineChildContractError):
                    continue  # off the parent's interior
                if serves_point(other, position) and (directory / _basename(other)).exists():
                    options.append(other)
        if not options:
            return placement

        def distance(p):
            j, i = position
            off = (abs(_point_offset(p.i_parent_start, p.child_nx // p.parent_grid_ratio, i)),
                   abs(_point_offset(p.j_parent_start, p.child_ny // p.parent_grid_ratio, j)))
            return max(off), sum(off), p.j_parent_start, p.i_parent_start

        chosen = min(options, key=distance)
        path = directory / _basename(chosen)
    else:
        path = Path(choice).resolve()
        try:
            stored = _header(path)["placement"]
        except (KeyError, OSError, TypeError, ValueError, ArithmeticError):
            return placement  # select_strip says why the strip cannot be read
        if not isinstance(stored, dict) or stored == want or set(stored) != set(want):
            return placement
        if any(stored[key] != want[key] for key in want
               if key not in ("i_parent_start", "j_parent_start")):
            return placement  # another grid or child: select_strip names it
        try:
            chosen = OfflineChildPlacement(**stored)
        except (TypeError, ValueError, OfflineChildContractError):
            return placement
        if not serves_point(chosen, position):
            return placement
    j, i = position
    lat, lon = point
    off_i = _point_offset(chosen.i_parent_start, chosen.child_nx // chosen.parent_grid_ratio, i)
    off_j = _point_offset(chosen.j_parent_start, chosen.child_ny // chosen.parent_grid_ratio, j)
    print(f"woof downscale: parent strip {path.name} was written at parent start "
          f"({chosen.i_parent_start}, {chosen.j_parent_start}); --point ({lat:g}, {lon:g}) "
          f"alone gives ({placement.i_parent_start}, {placement.j_parent_start}). "
          f"The point lies in that child's central parent cells (its centre is "
          f"{abs(off_i):.2f} parent cells from the point in i and {abs(off_j):.2f} in j), "
          "so the child takes the strip's placement: terrain, surface and boundaries "
          f"all at ({chosen.i_parent_start}, {chosen.j_parent_start}).", flush=True)
    return chosen


def initial_strip_history(path, binding, cadence):
    """One full frame starts the child even before the next history is due."""
    from woof.offline_child import ParentHistoryContract, inspect_parent_history_frame

    frame = inspect_parent_history_frame(path, source_mp_physics=int(binding.mp_physics))
    return ParentHistoryContract(
        frames=(frame,), interval_seconds=cadence, geometry_sha256=frame.geometry_sha256,
        source_kind=frame.source_kind, source_mp_physics=frame.source_mp_physics,
        physics_binding=binding, max_boundary_interval_seconds=cadence)


def _through(header):
    if not header["index"]:
        return "no complete snapshots"
    origin = datetime.fromisoformat(header["origin"])
    end = header["index"][-1][0] * _step(header)
    return (origin + timedelta(seconds=float(end))).isoformat() + "Z"


def restart_step(header):
    if "step_num" in header or "step_den" in header:
        return _step(header)
    return None


def point_child_step(path, parent_step, ratio):
    """Derive from the same tick counts the parent used to choose its cadence."""
    from woof.offline_child import OfflineChildContractError

    if path is None:
        return None if parent_step is None else parent_step / ratio
    try:
        header = _header(path)
        differences = _step_differences(header, parent_step)
        if differences:
            raise ValueError("; ".join(differences))
        if "child_step" in header:
            return Fraction(header["child_step"])
        # A variable-clock parent has no one step to divide: the child takes
        # its own spacing's step, a whole part of the record interval.
        return None if header.get("clock") == "variable" else _step(header) / ratio
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError) as error:
        raise OfflineChildContractError(f"invalid parent strip {path}: {error}") from error


def _step_differences(header, parent_step):
    """The parent step the strip was written on against the parent restart's, both named."""
    if parent_step is None or header.get("clock") == "variable" or parent_step == _step(header):
        return []
    return [f"parent step differs: strip {_step(header)} s, parent restart {parent_step} s"]


def aligned_interval(seconds, step, label, *, whole_seconds=False):
    """Keep the physics clock fixed. File names have whole-second precision."""
    if not seconds or _fraction(seconds) % step == 0:
        return seconds
    unit = step.numerator if whole_seconds else step
    adjusted = max(1, round(_fraction(seconds) / unit)) * unit
    print(f"woof downscale: {label} adjusted from {seconds:g} to {float(adjusted):g} s "
          f"for child dt = {step} s.", flush=True)
    return float(adjusted)


def point_boundary_clocks(path, health_seconds, frame_seconds):
    """Include the actual seam when deriving a point child's timestep."""
    from woof.offline_child import OfflineChildContractError

    if path is None:
        return health_seconds, frame_seconds
    try:
        interval = Fraction(_header(path)["interval"])
        if interval <= 0:
            raise ValueError("strip interval must be positive")
        return health_seconds, float(interval)
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError) as error:
        raise OfflineChildContractError(f"invalid parent strip {path}: {error}") from error


def strip_differences(header, placement, contract, cfg):
    """Each way the strip differs from the child asking for it, both values named."""
    saved, want = header["placement"], asdict(placement)
    found = []

    def pair(*keys, sep=","):
        return (sep.join(str(saved.get(k)) for k in keys),
                sep.join(str(want[k]) for k in keys))

    for keys, label, sep in ((("parent_nx", "parent_ny"), "parent grid differs: strip {}, request {}", "x"),
                             (("parent_grid_ratio",), "ratio differs: strip {}, request {}", ","),
                             (("child_nx", "child_ny"), "child size differs: strip {}, request {}", "x"),
                             (("i_parent_start", "j_parent_start"),
                              "child placement differs: strip i,j start {}, request {}", ",")):
        if any(saved.get(k) != want[k] for k in keys):
            found.append(label.format(*pair(*keys, sep=sep)))
    extra = sorted(set(saved) ^ set(want))
    for key in extra:
        # A placement field one side carries and the other does not (a
        # strip from another release's placement record): both values.
        found.append(f"child placement field {key} differs: "
                     f"strip {saved.get(key, 'absent')}, request {want.get(key, 'absent')}")
    if saved != want and not found:
        # A placement field none of the clauses above names: still a mismatch.
        found.append(f"child placement differs: strip {saved}, request {want}")
    levels = contract.frames[0].dimensions["bottom_top"]
    if header["nz"] != levels:
        found.append(f"vertical levels differ: strip {header['nz']}, parent history {levels}")
    if header["mp"] != contract.source_mp_physics:
        found.append(f"microphysics differs: strip mp_physics {header['mp']}, "
                     f"parent history {contract.source_mp_physics}")
    if not cfg.spec_bdy_width <= header["width"] <= min(cfg.nx, cfg.ny):
        found.append(f"width does not fit: strip {header['width']} columns, child needs "
                     f"{cfg.spec_bdy_width} to {min(cfg.nx, cfg.ny)}")
    if cfg.use_theta_m and not header["moist"]:
        found.append("moisture differs: strip carries no moist theta (THM), "
                     "child runs use_theta_m")
    return found


def select_strip(choice, contract, placement, cfg, *, until_end=False, parent_step=None,
                 child_step=None):
    """Auto falls back only when the requested box has no archive."""
    from woof.offline_child import OfflineChildContractError

    path = strip_candidate(choice, contract, placement)
    if path is None:
        if until_end:
            raise OfflineChildContractError("--until-strip-end requires a matching parent strip")
        if len(contract.frames) < 2:
            raise OfflineChildContractError("one initial history frame requires a matching parent strip")
        return None
    try:
        header = _header(path)
        differences = _step_differences(header, parent_step) + strip_differences(
            header, placement, contract, cfg)
        if differences:
            raise ValueError("; ".join(differences))
        interval = Fraction(header["interval"])
        origin = datetime.fromisoformat(header["origin"])
        elapsed = (contract.start_time - origin).total_seconds() - header["delay"]
        first = _fraction(elapsed) / interval
        count = math.ceil(_fraction(cfg.run_seconds) / interval)
        dt = child_step if child_step is not None else _fraction(cfg.dt)
        if float(dt) != float(cfg.dt):
            raise ValueError(f"child step differs: strip child step {dt} s, "
                             f"child dt {_fraction(cfg.dt)} s")
        if interval % dt:
            raise ValueError(f"strip interval does not span whole child steps: strip interval "
                             f"{interval} s, child dt {dt} s")
        if first < 0 or first % 1:
            records = origin + timedelta(seconds=float(header["delay"]))
            raise ValueError(
                ("strip starts after the child: " if first < 0 else
                 "child start is between two strip records: ")
                + f"strip records every {interval} s from {records.isoformat()}Z, "
                f"child start {contract.start_time.isoformat()}Z")
        available = len(header["index"]) - 1 - int(first)
        if available < 1 or (available < count and not until_end):
            requested = contract.start_time + timedelta(seconds=float(cfg.run_seconds))
            tip = (" Use --until-strip-end to stop at the last complete record."
                   if available > 0 else " Need two complete snapshots from the child start.")
            raise ValueError(f"strip covers through {_through(header)}, "
                             f"child requested through {requested.isoformat()}Z.{tip}")
        return ParentStrip(path, header, int(first), min(count, available), interval)
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError) as error:
        raise OfflineChildContractError(f"invalid parent strip {path}: {error}") from error


class _Window:
    """Pack opposite sides. The unused staggered face bridges the two halves."""

    def __init__(self, placement, width, axis):
        self.parent_nx, self.parent_ny = placement.parent_nx, placement.parent_ny
        self.placement = placement
        self.width = width
        self.axis = axis
        self.tables = {}

    def registration(self, stagger, *, wrapper):
        key = (stagger, wrapper)
        if key not in self.tables:
            reg = self.placement.registration(stagger, wrapper=wrapper)
            width = self.width

            def ends(arr, extra):
                return np.concatenate((arr[:width + extra], arr[-width:]))

            if self.axis == 0:
                reg = replace(reg, ci=ends(reg.ci, reg.xstag), ip=ends(reg.ip, reg.xstag),
                              nxc=2 * width + reg.xstag)
            else:
                reg = replace(reg, cj=ends(reg.cj, reg.ystag), jp=ends(reg.jp, reg.ystag),
                              nyc=2 * width + reg.ystag)
            self.tables[key] = reg
        return self.tables[key]


class _Donors:
    """The starting history supplies static fields and the archive identity."""

    def __init__(self, strip, contract, placement, *, geography, child_cfg, **kwargs):
        from woof import offline_child as oc

        self.strip = strip
        self.anchored = False
        self.info = contract.frames[0]
        mp = contract.source_mp_physics
        moist = strip.header["moist"]
        self.coords = _coordinates(placement, strip.header["width"])
        self.layout = list(_layout(_inventory(mp, moist), self.coords, strip.header["nz"]))
        self.width = child_cfg.spec_bdy_width
        self.windows = [_Window(placement, self.width, i) for i in range(2)]
        self.options = dict(source_mp_physics=mp, physics_binding=contract.physics_binding,
                            child_cfg=child_cfg, geography=geography, **kwargs)
        with oc._ParentHistory(self.info.path) as dataset:
            self.raw, self.moisture = oc._raw_parent_state(dataset, mp, use_theta_m=moist)
            extra = oc._INITIAL_CORE_FIELDS if geography is not None else ("PHB", "P", "PB")
            if mp == 28 and geography is not None:
                extra += oc._AEROSOL_SURFACE_EMISSION_WRF
            for name in extra:
                if name not in self.raw:
                    self.raw[name] = oc._read_record(dataset, name)
            self.vertical = oc._vertical_coefficients(self.raw, dataset)
        mapping = oc._scheme_wrf_to_state(mp)
        self.arrays = {}
        for name, _, levels, _ in self.layout:
            fields, key = ((self.raw, name) if name in self.raw else
                           (self.moisture, mapping[name]))
            fields[key] = fields[key].copy()
            self.arrays[name] = fields[key].reshape(levels, -1)

    def sides(self, i):
        from woof import offline_child as oc

        data = self.strip.record(i, self.layout[-1][-1].stop)
        if not np.isfinite(data).all():
            raise oc.OfflineChildContractError("non-finite strip record")
        for name, stagger, levels, span in self.layout:
            array = self.arrays[name]
            indices = self.coords[stagger]
            values = data[span].reshape(levels, -1)
            if not self.anchored and (i != 0 or not np.array_equal(array[:, indices], values)):
                raise oc.OfflineChildContractError(
                    f"parent strip {name} does not match the initial history frame")
            array[:, indices] = values
        self.anchored = True
        oc._validate_parent_mass_fields(self.moisture)
        sides = {}
        for window, pair in zip(self.windows, _SIDES):
            snap = oc.interpolate_parent_boundary_snapshot(
                self.info.path, window, _donors=self, **self.options)
            for side in pair:
                sides[side] = oc.extract_lateral_side(snap.fields, side, self.width)
        return sides


class _Intervals:
    """Bounded, random-access lateral tables shared by all child tiles."""

    validate = None
    window_cache_size = 2

    def __init__(self, donors, report):
        from threading import Lock

        dt = donors.strip.interval
        self.bounds = tuple((float(i * dt), float((i+1) * dt))
                            for i in range(donors.strip.count))
        self.lock = Lock()
        self.donors = donors
        self.report = report
        self.previous = None
        self.cache = {}
        self.pool = None
        self.pending = None
        self.fingerprints = {}

    def start_prefetch(self):
        """Prepare one future seam while the solver advances the current one."""
        self.device = None
        if self.donors.options["backend"] == "cuda":
            import cupy as cp
            self.device = cp.cuda.Device().id
            # CuPy retains a separate pool arena for each non-blocking
            # stream. The single worker needs just one for the entire run.
            self.stream = cp.cuda.Stream(non_blocking=True)
        self.pool = ThreadPoolExecutor(max_workers=1)
        if _CLEANUP.get() is not None:
            _CLEANUP.get().callback(self.close)
        self[0]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
            self.pending = None

    def _prepare(self, i):
        if self.device is None:
            return self._build(i)
        import cupy as cp
        with cp.cuda.Device(self.device), self.stream:
            return self._build(i)

    def setup_digest(self, digest):
        """Hash every FP32 table once for each distinct setup and zone.

        Rebuilding every interval at every checkpoint would cost more than
        integration. This series has immutable tables, each reconstructed
        from the same verified records, including on a nonsequential read.
        """
        from woof.state_serialization_contract import _lateral_fingerprint_interval

        key = digest.digest()
        if key not in self.fingerprints:
            for interval in self:
                _lateral_fingerprint_interval(digest, interval)
            self.fingerprints[key] = digest.hexdigest()
        return self.fingerprints[key]

    def __len__(self):
        return len(self.bounds)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(self[i] for i in range(*key.indices(len(self))))
        i = range(len(self))[key]
        with self.lock:
            if i not in self.cache:
                interval = None
                if self.pending is not None:
                    index, job = self.pending
                    self.pending = None
                    result = job.result()
                    if i == index:
                        interval = result
                if interval is None:
                    interval = (self._build(i) if self.pool is None else
                                self.pool.submit(self._prepare, i).result())
                if self.validate is not None:
                    self.validate(interval)
                if len(self.cache) == self.window_cache_size:
                    del self.cache[next(iter(self.cache))]
                self.cache[i] = interval
            if (self.pool is not None and self.pending is None and
                    i + 1 < len(self) and i + 1 not in self.cache):
                self.pending = (i + 1, self.pool.submit(self._prepare, i + 1))
            return self.cache[i]

    def _build(self, i):
        from woof import offline_child as oc
        from woof.ingest.lateral_bc import _outermost_row

        start, end = self.bounds[i]
        left = (self.previous[1] if self.previous and self.previous[0] == i
                else self.donors.sides(i))
        right = self.donors.sides(i + 1)
        self.previous = (i + 1, right)
        iv = oc._single_precision_interval(oc.build_lateral_interval_from_sides(
            left, right, start_seconds=start, end_seconds=end))
        # The served table is the source table itself. Record dry rows as null.
        cfg = self.donors.options["child_cfg"]
        for name in oc.child_condensate(cfg, iv.fields):
            fractions = self.report["served_fraction_of_source_by_side"].setdefault(name, {})
            for side in right:
                table = getattr(iv.fields[name], side)
                value = _outermost_row(table.value, side)
                span = np.float32(min(end, cfg.run_seconds) - start)
                last = value + _outermost_row(table.tendency, side) * span
                fractions.setdefault(side, None)
                if (value > 0).any() or (last > 0).any():
                    fractions[side] = 1.0
            self.report["served_fraction_of_source"][name] = 1.0 if any(fractions.values()) else None
        for field in iv.fields.values():
            for side in right:
                for _, array in getattr(field, side).array_items():
                    array.flags.writeable = False
        return oc.record_built_end_frame(replace(iv, ring_prepared=True), iv.end_frame_sha256)


def strip_boundaries(strip, contract, placement, *, child_cfg, **options):
    from woof import offline_child as oc

    started = time.perf_counter()
    donors = _Donors(strip, contract, placement, child_cfg=child_cfg, **options)
    report = oc.child_edge_plan(child_cfg, float(strip.interval))
    report.update(near_zero=[], served_fraction_of_source={},
                  served_fraction_of_source_by_side={})
    intervals = _Intervals(donors, report)
    intervals[0]
    boundaries = oc.LateralBoundaries(intervals, child_cfg.spec_bdy_width,
                                      child_cfg.spec_zone, child_cfg.relax_zone)
    return oc.OfflineBoundaryResult(boundaries, (), time.perf_counter() - started), report


def use_strip(strip, cfg, *, announce):
    if announce:
        import sys
        seconds = float(strip.interval)
        print(f"Child edge uses parent strip {strip.path.name} every {seconds:g} s "
              f"through {strip.through} with linear interpolation and no hold.", file=sys.stderr, flush=True)
        if 20 * seconds > max(3000, 4 * min(cfg.dx, cfg.dy)):
            print("WARNING: A storm moving at 20 m/s can cross a core between strip "
                  "records. Shorten --strip-steps.", file=sys.stderr, flush=True)
    return replace(cfg, lbc_hydrometeor_envelope_km=0.0,
                   run_seconds=min(cfg.run_seconds, float(strip.count * strip.interval)))


def plan_boundary_source(strip, cfg, frame_seconds, transport, *, announce, source_mp=None):
    """Resolve the same forcing for plan review and execution.

    A strip carries consecutive donor states. Both frame overrides belong
    to the fallback path, including an explicit hold in the child config.
    """
    from woof.offline_edge import plan_child_edge

    if strip is not None:
        cfg = use_strip(strip, cfg, announce=announce)
        frame_seconds = float(strip.interval)
        transport = "linear"
    edge, summary = plan_child_edge(
        cfg, frame_seconds, transport, source_mp=source_mp if strip is None else None,
        announce=announce and strip is None)
    return cfg, edge, summary

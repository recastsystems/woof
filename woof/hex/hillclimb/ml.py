# SPDX-License-Identifier: Apache-2.0
"""Content-addressed learned corrections and dev-only training provenance. No model imports at CLI startup."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from functools import lru_cache
import math
from pathlib import Path
import re
import shutil

from .bench_common import (MANIFEST_FILE, all_cases, bench_root, canonical_json, cases_table_sha256,
                           cycle_datetime, dir_lock, load_cases, sha256_file, sha256_text, write_json)

SCHEMA = "gpuwm-hex.hillclimb-training/1"
COLUMN = "ColumnPhysicsCorrector"
FILES = {COLUMN: "weights.npz", "ColumnNet": "weights.pt", "PhysConvNetV2": "weights.pt"}
FORMS = ("column", "learned", "ai-start", "ai-boundary", "hybrid")
AUTOGRAD = ("v0", "v0i", "v0x", "v1", "trajectory")
CAPS = {"theta": 10.0 / 86400, "qv": .005 / 86400, "u": 15.0 / 86400, "v": 15.0 / 86400}
COLUMN_CAPS = {"theta": .4 / 3600, "qv": .0002 / 3600}
LIMITS = {**CAPS, "theta": .003, "qv": .000002}
ENV = "WOOF_HEX_HILLCLIMB_MODEL"
HASH = re.compile(r"[0-9a-f]{64}")


def option_rows():
    rows = {}

    def add(name, kind, default, description, *, via=None, **fields):
        oid = "ml." + name
        rows[oid] = {"id": oid, "kind": kind, "default": default, "description": description,
                     "source": {"kind": "ml", "field": name}, "conflicts": [],
                     "gradient": {"available": bool(via), **({"via": via} if via else {})}, **fields}

    add("weights", "string", None, "Registered weights SHA-256. The manifest must pass the training split checks.",
        via="hillclimb train differentiates the column network parameters, not the file name")
    add("architecture", "enum", None, "Network matching the registered weights.", values=list(FILES))
    add("form", "enum", None, "Column, stepwise learned correction, AI state or hybrid wiring.", values=list(FORMS))
    add("autograd", "enum", None, "Torch bridge reverse form used for fitting.", values=list(AUTOGRAD))
    add("scale", "float", 1., "Multiply the predicted rates before the final physical cap.",
        via="column network output in the differentiable training window")
    for key, units in (("theta", "K/s"), ("qv", "kg/kg/s"), ("u", "m/s²"), ("v", "m/s²")):
        limit = LIMITS[key]
        add("cap_" + key, "float", None, f"Absolute {key} correction limit ({units}). Zero disables this channel.",
            range=[0., limit], via=("hillclimb train at the fitted column caps"
                                     if key in COLUMN_CAPS else None))
    add("duration_steps", "int", 0, "Apply the correction for the first N steps, or every step if zero.",
        range=[0, 1000000])
    add("state_fraction", "float", 1., "Fraction of the mapped AI state blended with the background.",
        range=[0., 1.], via="torch_bridge.remap.StateMap.to_hex")
    return rows


def settings(options):
    return {k[3:]: v for k, v in options.items() if k.startswith("ml.")}


def _check_cap(field, value, where):
    if (type(value) not in (int, float) or not 0 <= value <= LIMITS[field]
            or not math.isfinite(value)):
        raise ValueError(f"{where}: ml.cap_{field} must be finite in [0, {LIMITS[field]}]")


def check_options(opts):
    if not opts:
        return
    for field in LIMITS:
        if "cap_" + field in opts:
            _check_cap(field, opts["cap_" + field], "recipe")
    form = opts.get("form") or ("column" if opts.get("architecture", COLUMN) == COLUMN else "learned")
    if form not in FORMS:
        raise ValueError(f"ml.form must be one of {FORMS}")
    if form not in ("ai-start", "ai-boundary"):
        if not isinstance(opts.get("weights"), str) or not HASH.fullmatch(opts["weights"]):
            raise ValueError("ml.weights needs the 64 lowercase hex digits of registered weights, never a file path")
        arch = opts.get("architecture")
        if arch not in FILES:
            raise ValueError("ml.architecture must name the network in the training manifest")
        if form in ("column", "learned") and (form == "column") != (arch == COLUMN):
            raise ValueError(f"ml.form={form} does not run ml.architecture={arch}")
        if arch == COLUMN and any(k in opts for k in ("cap_u", "cap_v")):
            raise ValueError("the column network has only theta and qv heads, no wind rate to cap")
    elif set(opts) - {"form", "state_fraction", "autograd"}:
        raise ValueError("combine state and tendencies with ml.form=hybrid")
    if form in ("column", "learned") and "state_fraction" in opts:
        raise ValueError("ml.state_fraction needs a mapped AI state")


def seal_manifest(data):
    body = {k: v for k, v in data.items() if k != "manifest_sha256"}
    return {**body, "manifest_sha256": sha256_text(canonical_json(body))}


def _time(value):
    if not isinstance(value, str):
        raise ValueError("source and window times must be ISO UTC strings")
    when = datetime.fromisoformat(value)
    if when.tzinfo is None or when.utcoffset() != timedelta(0):
        raise ValueError(f"{value}: expected a UTC timestamp with offset or Z")
    return when.astimezone(timezone.utc)


def _interval(row):
    start, end = _time(row.get("begin_utc")), _time(row.get("end_utc"))
    if end < start:
        raise ValueError("training interval ends before it begins")
    return start, end


@lru_cache(maxsize=1)
def _pinned():
    return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))["derived"]


def start_pin(cid):
    # Most v1 starts were frozen before the portable content digest was recorded.
    row = _pinned()[f"start/{cid}/init.nc"]
    if row.get("content_sha256"):
        return "init_content_sha256", row["content_sha256"]
    if row.get("file_sha256_this_build"):
        return "init_sha256", row["file_sha256_this_build"]
    raise ValueError(f"{cid}: no frozen start hash available")


def start_hash(cid):
    return start_pin(cid)[1]


def check_manifest(m):
    if not isinstance(m, dict) or m.get("schema") != SCHEMA:
        raise ValueError(f"need a {SCHEMA} manifest")
    if seal_manifest(m) != m:
        raise ValueError("training manifest seal failed")
    if m.get("cases_sha256") != cases_table_sha256():
        raise ValueError("training case table differs from the frozen benchmark")
    arch = m.get("architecture")
    if arch not in FILES or m.get("weights_file") != FILES[arch]:
        raise ValueError("unknown architecture or wrong weights file for it")
    if not isinstance(m.get("weights_sha256"), str) or not HASH.fullmatch(m["weights_sha256"]):
        raise ValueError("missing or invalid weights digest")
    if m.get("autograd") not in AUTOGRAD:
        raise ValueError("name the bridge autograd form used in training")
    caps = m.get("caps")
    required = COLUMN_CAPS if arch == COLUMN else CAPS
    if not isinstance(caps, dict) or set(caps) != set(required):
        raise ValueError(f"the manifest must give physical caps for {sorted(required)}")
    for field, cap in caps.items():
        _check_cap(field, cap, "training manifest")
    for key in ("training_cases", "windows", "sources"):
        if not isinstance(m.get(key), list) or not m[key]:
            raise ValueError(f"training manifest must list {key}")
    ids = m["training_cases"]
    if not all(isinstance(c, str) for c in ids) or len(set(ids)) != len(ids):
        raise ValueError("training cases must be distinct case ids")
    if (m.get("training_kind") == "hex-trajectory") != (m.get("autograd") == "trajectory"):
        raise ValueError("the trajectory method requires a verified historical data manifest")
    if m.get("training_kind") == "hex-trajectory":
        from .fast_data import training_provenance
        expected = training_provenance()
        if arch != COLUMN or any(m.get(k) != value for k, value in expected.items()):
            raise ValueError("need the pinned 2016 Hex and ERA5 training windows and hashes. "
                             "Held-out, locked and unlisted inputs cannot enter the fit")
        for w in m["windows"]:
            begin, end = _interval(w)
            for c in all_cases(load_cases()):
                initial = cycle_datetime(c)
                if begin <= initial + timedelta(hours=load_cases()["hours"] + 1) and end >= initial - timedelta(hours=1):
                    raise ValueError("trajectory observations overlap a scored window")
        return
    table = load_cases()
    dev = {c["id"]: c for c in all_cases(table) if c["split"] == "dev"}
    for cid in ids:
        if cid not in dev:
            raise ValueError(f"{cid}: locked or unknown case cannot enter training")
    windows, starts = set(), set()
    for w in m["windows"]:
        if not isinstance(w, dict) or w.get("case") not in ids:
            raise ValueError("each training window must name a declared dev case")
        cid = w["case"]
        begin, end = _interval(w)
        start = cycle_datetime(dev[cid])
        if not start <= begin < end <= start + timedelta(hours=table["hours"]):
            raise ValueError(f"{cid}: training window outside its dev simulation")
        windows.add(cid)
    for source in m["sources"]:
        if not isinstance(source, dict) or not isinstance(source.get("sha256"), str) or not HASH.fullmatch(source["sha256"]):
            raise ValueError("each training source needs its SHA-256")
        kind = source.get("kind")
        if kind == "frozen-start":
            cid = source.get("case")
            if cid not in ids or source["sha256"] != start_hash(cid):
                raise ValueError(f"{cid}: training input is not the declared frozen dev start")
            starts.add(cid)
        elif kind == "observations":
            if not isinstance(source.get("dataset"), str) or not source["dataset"].strip():
                raise ValueError("an observation source needs a named dataset and UTC interval")
            begin, end = _interval(source)
            for c in all_cases(table):
                initial = cycle_datetime(c)
                # Include the scorer's one-hour observation matching tolerance at the endpoints.
                if begin <= initial + timedelta(hours=table["hours"] + 1) and end >= initial - timedelta(hours=1):
                    raise ValueError("training observations overlap a scored window or its observation tolerance")
            if source.get("case") is not None and source["case"] not in ids:
                raise ValueError("training observations name a case outside the declared dev cases")
        else:
            raise ValueError(f"{kind!r}: no checkable provenance for this source. Outside analyses, increments "
                             "and untracked parent weights can contain scored data")
    if starts != set(ids) or windows != set(ids):
        raise ValueError("every training case needs its frozen start and training window")


def validate_artifact(directory):
    folder = Path(directory)
    mp = folder / "manifest.json"
    if mp.is_symlink() or not mp.is_file():
        raise ValueError(f"{mp}: missing local training manifest, cannot exclude test leakage")
    m = json.loads(mp.read_text(encoding="utf-8"))
    check_manifest(m)
    path = folder / m["weights_file"]
    if path.is_symlink() or not path.is_file() or sha256_file(path) != m["weights_sha256"]:
        raise ValueError("weights missing, linked or different from the training manifest SHA-256")
    if m["architecture"] == COLUMN:
        from .ml_runtime import column_arrays
        column_arrays(path)
    return m


def register_artifact(directory, root=None):
    m = validate_artifact(directory)
    dest = bench_root(root) / "models" / m["weights_sha256"]
    with dir_lock(dest):
        if (dest / "manifest.json").exists():
            if validate_artifact(dest) != m:
                raise ValueError("these weights already have a different manifest in this benchmark root")
        else:
            target = dest / m["weights_file"]
            if target.exists() or target.is_symlink():
                raise ValueError("incomplete model registration. Use a clean benchmark root")
            with (Path(directory) / m["weights_file"]).open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if sha256_file(target) != m["weights_sha256"]:
                raise ValueError("weights changed during registration")
            write_json(dest / "manifest.json", m)
    return validate_artifact(dest)


def resolve(opts, root=None):
    check_options(opts)
    if opts.get("form") in ("ai-start", "ai-boundary", "hybrid"):
        raise ValueError("a global benchmark recipe cannot read an unverified AI frame. Supply a traceable "
                         "state at the forecast origin through the bridge")
    folder = bench_root(root) / "models" / opts["weights"]
    m = validate_artifact(folder)
    if m["weights_sha256"] != opts["weights"] or m["architecture"] != opts["architecture"]:
        raise ValueError("recipe architecture or weights differ from the registered manifest")
    if opts.get("autograd", m["autograd"]) != m["autograd"]:
        raise ValueError("ml.autograd differs from the method used to fit these weights")
    return folder, m


def binding(opts, root=None):
    folder, m = resolve(opts, root)
    return {"weights_sha256": m["weights_sha256"], "manifest_sha256": m["manifest_sha256"],
            "architecture": m["architecture"], "training_cases": m["training_cases"],
            "caps": {k: opts.get("cap_" + k, v) for k, v in m["caps"].items()},
            "scale": opts.get("scale", 1.), "duration_steps": opts.get("duration_steps", 0),
            "autograd": m["autograd"]}


def forecast_env(opts, root, init, grid, evidence):
    folder, m = resolve(opts, root)
    metadata = binding(opts, root)
    config = {**metadata, "weights": str(folder / m["weights_file"]), "init": str(Path(init).resolve()),
              "grid": str(Path(grid).resolve()), "evidence": str(Path(evidence).resolve())}
    return {ENV: canonical_json(config)}, metadata

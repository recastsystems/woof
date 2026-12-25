"""Orchestration only. Rust owns field I/O; the GPU kernels own every field operation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time


def _native(name: str, variable: str) -> Path:
    """The bundled ``rw_bathy`` through the artifact ladder every door uses.

    The override, the packaged and user bridge directories, then the
    tools/rw-bathy build; staged from this release's bundle on first use
    when absent (it is on demand).  Before 2.9.4 this searched only PATH,
    the checkout build and the packaged directory, so an installed surge
    door never found the binary ``woof fetch-bridges`` stages.
    """
    from woof import bridges
    filename = bridges.executable_name(name)

    def find():
        return bridges.find_artifact(variable, filename, crate_relative="tools/rw-bathy")

    found = find()
    if found is None and bridges.fetch_on_demand(name):
        found = find()
    if found is not None:
        return Path(found).resolve()
    raise FileNotFoundError(
        f"Missing {name}; run woof fetch-bridges --partial --artifact {name}, build tools/rw-bathy "
        f"with cargo build --release --locked --offline, or set {variable}")


def _call(command, *, log: Path, timeout=1800):
    with log.open("w") as stream:
        done = subprocess.run([str(x) for x in command], stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    if done.returncode:
        said = "\n".join(log.read_text(errors="replace").strip().splitlines()[-12:])
        raise RuntimeError(f"{Path(command[0]).name} {command[1]} stopped:\n{said}\n(whole log: {log})")


def prepare(config: Path, out: Path) -> Path:
    """Prepare native binary transfer buffers from local public-source NetCDF."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bridge = _native("rw_bathy", "GPUWM_RW_BATHY")
    _call([bridge, "prepare", Path(config).resolve(), out], log=out / "prepare.log")
    return out / "prepared.json"


def solve(parameters: dict, arrays: dict, raw: Path) -> dict:
    """Integrate one prepared case on the current GPU and write its raw planes and receipt.

    Python launches kernels and writes output; every field operation is a kernel of kernels/surge.cu.
    64 explicit steps are queued between host reads, and the thread sleeps while the GPU works.
    """
    import cupy as cp
    import numpy as np
    from . import _gpu
    begin = time.monotonic()
    launch = _gpu.kernels("surge.cu")
    p = _gpu.record(_gpu.PARAMETERS, **parameters)
    nx, ny, nt, ng = (int(p[n][0]) for n in ("nx", "ny", "nt", "ng"))
    duration, interval = float(p["duration"][0]), float(p["output_interval"][0])
    if (nx < 3 or ny < 3 or nt < 2 or p["fx"][0] < 2 or p["fy"][0] < 2 or not 0 <= ng <= 100000
            or duration <= 0 or interval <= 0):
        raise ValueError("invalid native surge dimensions/times")
    count, faces_x, faces_y = nx * ny, (nx + 1) * ny, nx * (ny + 1)
    allocated = [0]

    def empty(shape, dtype=cp.float32):
        array = cp.empty(shape, dtype)
        allocated[0] += array.nbytes
        return array

    def upload(name, dtype):
        array = cp.asarray(np.ascontiguousarray(arrays[name], dtype=dtype))
        allocated[0] += array.nbytes
        return array

    def wait():
        event = cp.cuda.Event(block=True)  # the thread sleeps instead of spinning on the driver
        event.record()
        event.synchronize()

    with cp.cuda.Stream():
        bed, forcing = upload("bed", np.float32), upload("forcing", np.float32)
        times, tides = upload("times", np.float64), upload("tides", np.float64)
        cells = upload("gauge_cells", np.int32) if ng else empty(1, cp.int32)
        u, first, second = (empty(count * _gpu.STATE_BYTES, cp.uint8) for _ in range(3))
        xf, yf = empty(faces_x * _gpu.FLUX_BYTES, cp.uint8), empty(faces_y * _gpu.FLUX_BYTES, cp.uint8)
        max_eta, max_depth, eta, theta = (empty(count) for _ in range(4))
        gauges, clock, stats = empty(max(ng, 1)), empty(_gpu.CLOCK.itemsize, cp.uint8), empty(
            _gpu.STATISTICS.itemsize, cp.uint8)
        host = np.zeros(1, _gpu.CLOCK)

        def put(target, row):
            target.set(np.frombuffer(row.tobytes(), np.uint8))

        def get(source, dtype):
            wait()
            return np.frombuffer(source.get().tobytes(), dtype).copy()

        put(clock, host)
        launch("init", count, (p, bed, u, max_eta, max_depth))
        zero, one = np.int32(0), np.int32(1)

        def statistics():
            put(stats, _gpu.record(_gpu.STATISTICS, min_h=np.inf))
            launch("statistics", count, (p, u, bed, stats))
            return get(stats, _gpu.STATISTICS)[0]

        def half_step(state, target, stage, start=u, air=forcing, clock=clock, p=p, sea=None,
                      highest=(max_eta, max_depth)):
            launch("faces", faces_x, (p, state, bed, air, times, tides, clock, xf, zero, stage, sea))
            launch("faces", faces_y, (p, state, bed, air, times, tides, clock, yf, one, stage, sea))
            launch("draining", count, (p, state, xf, yf, clock, theta))
            launch("limit_faces", faces_x, (p, xf, theta, clock, zero))
            launch("limit_faces", faces_y, (p, yf, theta, clock, one))
            launch("advance", count, (p, state, start, target, bed, air, times, tides, clock, xf, yf,
                                      stage, *highest))

        # With a tide the same sea runs a second time without weather, its edge held at the tide: the first one
        # needs that current outside its open edge, or half of an arriving tide is taken for a wave going out.
        tidal = bool(np.any(arrays["tides"]))
        if tidal:
            tide_u, tide_first, tide_second = (empty(count * _gpu.STATE_BYTES, cp.uint8) for _ in range(3))
            tide_clock, still = empty(_gpu.CLOCK.itemsize, cp.uint8), np.zeros((nt, 3, 2, 2), np.float32)
            put(tide_clock, host)
            still[:, 2] = p["reference_pressure"][0]
            q = _gpu.record(_gpu.PARAMETERS, **{**parameters, "fx": 2, "fy": 2, "fdlon": (nx + 1) * p["dlon"][0],
                                                "fdlat": (ny + 1) * p["dlat"][0], "fwest": p["west"][0] - p["dlon"][0],
                                                "fsouth": p["south"][0] - p["dlat"][0]})
            launch("init", count, (q, bed, tide_u, theta, theta))
            calm = dict(start=tide_u, air=cp.asarray(still), clock=tide_clock, p=q, highest=(theta, theta))

        initial = statistics()
        initialized = time.monotonic()
        frames, peak = [], dict(eta=0., speed=0., min_h=np.inf, mass=0., wet_land=0)

        def frame():
            launch("extract", count, (p, u, bed, eta))
            wait()
            eta.get().tofile(raw / f"water-level-{len(frames):04d}.f32")
            frames.append(float(host["t"][0]))

        frame()
        next_gauge = 0.
        with (raw / "gauges.csv").open("w", newline="\n") as series, \
                (raw / "diagnostics.csv").open("w", newline="\n") as diagnostics:
            series.write(",".join(["seconds"] + [f"gauge_{i}" for i in range(ng)]) + "\n")
            diagnostics.write("seconds,volume_m3,boundary_outflow_m3,roundoff_added_m3,mass_balance_error_m3,"
                              "max_eta_m,max_speed_ms,min_depth_m,wet_land_cells,steps\n")
            while True:
                now, steps = float(host["t"][0]), int(host["steps"][0])
                if now >= next_gauge - 1e-7 or now >= duration - 1e-7:
                    values = []
                    if ng:
                        launch("gauge", ng, (p, u, bed, cells, times, tides, clock, gauges))
                        wait()
                        values = [f"{v:.12g}" for v in gauges.get()]
                    series.write(",".join([f"{now:.12g}"] + values) + "\n")
                    series.flush()
                    s = statistics()
                    outflow, roundoff = float(host["boundary"][0]), float(host["roundoff"][0])
                    balance = float(s["volume"]) - float(initial["volume"]) + outflow - roundoff
                    relative = abs(balance) / max(float(initial["volume"]), 1.)
                    peak = dict(eta=max(peak["eta"], float(s["max_eta"])),
                                speed=max(peak["speed"], float(s["max_speed"])),
                                min_h=min(peak["min_h"], float(s["min_h"])),
                                mass=max(peak["mass"], relative),
                                wet_land=max(peak["wet_land"], int(s["wet_land"])))
                    diagnostics.write(",".join(f"{v:.15g}" for v in (
                        now, s["volume"], outflow, roundoff, balance, s["max_eta"], s["max_speed"],
                        s["min_h"])) + f",{int(s['wet_land'])},{steps}\n")
                    diagnostics.flush()
                    print(f"SURGE t={now:.0f} of {duration:.0f} s steps={steps} max_eta={s['max_eta']:.3f} m "
                          f"max_speed={s['max_speed']:.3f} m/s wet_land={int(s['wet_land'])} "
                          f"mass_rel={relative:.3g}", flush=True)
                    next_gauge += 600.
                if now >= duration - 1e-7:
                    break
                next_frame = min(duration, (int(now / interval + 1e-8) + 1) * interval)
                host["stop"] = stop = min(duration, next_frame, next_gauge)
                put(clock, host)
                while host["t"][0] < stop - 1e-8:
                    for _ in range(64):
                        launch("reset_wave", 1, (clock,), 1)
                        launch("wave", count, (p, u, clock))
                        if tidal:
                            launch("wave", count, (p, tide_u, clock))
                        launch("timestep", 1, (p, clock), 1)
                        half_step(u, first, zero, sea=tide_u if tidal else None)
                        if tidal:
                            launch("follow", 1, (clock, tide_clock), 1)
                            half_step(tide_u, tide_first, zero, sea=tide_u, **calm)
                        half_step(first, second, one, sea=tide_first if tidal else None)
                        if tidal:
                            half_step(tide_first, tide_second, one, sea=tide_first, **calm)
                            launch("keep", count, (p, tide_clock, tide_u, tide_second))
                        launch("tick", 1, (clock,), 1)
                        launch("keep", count, (p, clock, u, second))
                    host = get(clock, _gpu.CLOCK)
                    if host["bad"][0] or (tidal and get(tide_clock, _gpu.CLOCK)["bad"][0]):
                        raise RuntimeError("surge integration stopped: nonfinite state or negative depth "
                                           f"above 1e-4 m; worst={host['worst_negative'][0]:g}")
                if host["t"][0] >= next_frame - 1e-7:
                    frame()
        launch("mask_maxima", count, (p, max_eta))
        wait()
        max_eta.get().tofile(raw / "max-surge.f32")
        max_depth.get().tofile(raw / "max-inundation.f32")
        gpu = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"]
    (raw / "frames.json").write_text(json.dumps(frames) + "\n")
    receipt = dict(
        schema="gpuwm.surge-native.v1", solver="MUSCL hydrostatic HLL SSPRK2",
        gpu=gpu.decode() if isinstance(gpu, bytes) else str(gpu), allocated_device_bytes=allocated[0],
        duration_seconds=float(host["t"][0]), steps=int(host["steps"][0]), frames=len(frames),
        native_wall_seconds=time.monotonic() - begin, setup_seconds=initialized - begin,
        max_water_level_anomaly_m=peak["eta"], max_speed_ms=peak["speed"], min_depth_m=peak["min_h"],
        max_relative_mass_error=peak["mass"], roundoff_added_m3=float(host["roundoff"][0]),
        worst_negative_depth_m=float(host["worst_negative"][0]), peak_wet_land_cells=peak["wet_land"],
        cuda_graphs=False, parallelism="GPU, one stream, 64 explicit steps between host reads; output every "
                                       "600 simulated seconds")
    (raw / "native-receipt.json").write_text(json.dumps(receipt) + "\n")
    return receipt


def run(config: Path, out: Path, *, render: bool = True) -> dict:
    """Run the complete native door and publish its stage receipt last."""
    started = time.monotonic()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Prepared buffers are request owned. A new request never silently reuses
    # bathymetry or forcing from an earlier grid or cycle.
    prepared = prepare(config, out / "prepared")
    prep_end = time.monotonic()
    meta = json.loads(prepared.read_text())
    identity = hashlib.sha256(prepared.read_bytes()).hexdigest()[:16]
    import numpy as np  # binary views only; all field processing is native
    arrays = {k: np.memmap(prepared.parent / meta[k], dtype=dtype, mode="r")
              for k, dtype in (("bed", "<f4"), ("forcing", "<f4"), ("times", "<f8"),
                               ("tides", "<f8"), ("gauge_cells", "<i4"))
              if (prepared.parent / meta[k]).stat().st_size}
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    solver = dict(cuda_source_sha256=hashlib.sha256(
        (Path(__file__).parent / "kernels" / "surge.cu").read_bytes()).hexdigest())
    (raw / "solver.json").write_text(json.dumps(solver, indent=2) + "\n")
    solve(meta["parameters"], arrays, raw)
    solve_end = time.monotonic()
    bridge = _native("rw_bathy", "GPUWM_RW_BATHY")
    _call([bridge, "finish", prepared, raw, out], log=out / "finish.log")
    finish_end = time.monotonic()
    images = _render(out, raw, identity, render)
    render_end = time.monotonic()
    receipt = json.loads((out / "native-receipt.json").read_text())
    receipt.update(**solver, schema="gpuwm.surge-run.v1", config=str(Path(config).resolve()),
                   prepared_contract=meta, images=images,
                   stages=[dict(name=n, wall_seconds=b-a, parallelism=parallelism)
                           for n, a, b, parallelism in [
                               ("prepare", started, prep_end, "Rust Rayon"),
                               ("solve", prep_end, solve_end, receipt["parallelism"]),
                               ("netcdf_and_gauges", solve_end, finish_end, "Rust Rayon"),
                               ("render", finish_end, render_end, "rw_wrfbatch Rayon")]],
                   wall_seconds=render_end-started)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt

def _render(out: Path, raw: Path, identity: str, enabled: bool) -> list[str]:
    images = []
    if enabled:
        from woof import rustwx, render_layout
        renderer = rustwx.find_renderer()
        if renderer is None:
            raise FileNotFoundError("rw_wrfbatch is required for surge maps")
        for field in ("max_surge", "max_inundation_depth", "water_level"):
            paths, failures, skipped = rustwx.run_renderer(
                renderer, out / "surge.nc", store_root=out / "render-store" / identity / field,
                out_dir=out / "maps",
                products=f"var:wrf_{field}", frames="all" if field == "water_level" else str(len(json.loads((raw / "frames.json").read_text())) - 1),
                source_label="GPU nonlinear shallow water", layout_scale=1.6)
            # The generic importer reports unavailable atmospheric volumes
            # even when all requested surface planes rendered successfully.
            # They are not requested surge products and need no fake levels.
            requested_skips = [row for row in skipped if row[0] != "pressure-level products"]
            if failures or requested_skips or not paths:
                raise RuntimeError(f"surge map {field}: failures={failures}; skipped={skipped}")
            for path in paths:
                parts = render_layout.parse_engine_output(Path(path).name)
                if parts is None:
                    raise RuntimeError(f"renderer returned an unrecognized output name: {path}")
                domain, _, day = parts
                placed, note = render_layout.deliver(out / "maps", path,
                                                     domain=domain, product=field, day=day)
                if Path(placed).parent == out / "maps":
                    raise RuntimeError(f"surge map could not be filed: {note}")
                images.append(str(placed))
    return images


def finish(config: Path, out: Path, *, render: bool = True) -> dict:
    """Finish a completed native run, including recovery after a renderer failure.

    Recheck source hashes and controls before using archived GPU outputs.
    A new atmosphere, bathymetry, grid or tide must never borrow an old solve.
    """
    started = time.monotonic()
    out = Path(out).resolve()
    prepared = out / "prepared" / "prepared.json"
    meta = json.loads(prepared.read_text())
    checked = json.loads(prepare(config, out / "checked-inputs").read_text())
    keys = ("parameters", "grid", "epoch_start", "bathymetry", "atmosphere", "tides_enabled", "gauges")
    if any(meta[key] != checked[key] for key in keys):
        raise ValueError("completed native output belongs to different inputs or controls; run this request afresh")
    # Compare every transferred buffer too: variable selections can change
    # fields even when the source NetCDF file's hash stays the same.
    for key in ("bed", "forcing", "times", "tides", "gauge_cells"):
        if (prepared.parent / meta[key]).read_bytes() != (out / "checked-inputs" / checked[key]).read_bytes():
            raise ValueError(f"completed native output belongs to different {key}; run this request afresh")
    raw = out / "raw"
    native = json.loads((raw / "native-receipt.json").read_text())
    if (raw / "solver.json").is_file():
        native.update(json.loads((raw / "solver.json").read_text()))
    if native["duration_seconds"] != meta["parameters"]["duration"]:
        raise ValueError("native run is incomplete; postprocessing cannot replace the missing integration")
    bridge = _native("rw_bathy", "GPUWM_RW_BATHY")
    _call([bridge, "finish", prepared, raw, out], log=out / "finish.log")
    finished = time.monotonic()
    identity = hashlib.sha256(prepared.read_bytes()).hexdigest()[:16]
    images = _render(out, raw, identity, render)
    ended = time.monotonic()
    native.update(schema="gpuwm.surge-run.v1", config=str(Path(config).resolve()),
                  prepared_contract=meta, images=images, recovered_postprocessing=True,
                  stages=[dict(name="prepare", wall_seconds=meta["wall_seconds"], parallelism="Rust Rayon"),
                          dict(name="solve", wall_seconds=native["native_wall_seconds"], parallelism=native["parallelism"]),
                          dict(name="checked_netcdf_and_gauges", wall_seconds=finished-started, parallelism="Rust Rayon"),
                          dict(name="render", wall_seconds=ended-finished, parallelism="rw_wrfbatch Rayon")],
                  postprocessing_wall_seconds=ended-started,
                  wall_seconds=meta["wall_seconds"]+native["native_wall_seconds"]+ended-started)
    (out / "receipt.json").write_text(json.dumps(native, indent=2) + "\n")
    return native


# --- Names of 3.0.19, kept for programs that import them ---
import ctypes as C  # noqa: E402


class Parameters(C.Structure):
    _fields_ = [(n, C.c_int) for n in ("nx", "ny", "fx", "fy", "nt", "ng", "boundary_mask")] + [
        (n, C.c_double) for n in ("west", "south", "dlon", "dlat", "fwest", "fsouth", "fdlon", "fdlat",
                                 "duration", "max_dt", "output_interval")] + [
        (n, C.c_float) for n in ("dry", "manning", "cfl", "reference_pressure", "initial_level")]

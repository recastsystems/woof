"""Default-path identity: the ordinary idealized LES run, written by the
ordinary history and restart writers, under whichever woof is installed.

Run it under the published wheel and under the branch (in a clean process
each, no new switch set) and compare the digests: the branch's changes to
the default path (the history writer's library load, the card lock and the
multi-run plan door) must leave these bytes unchanged.

    python tools/les_default_identity.py OUTDIR [--nx 117 --nz 118 --steps 200]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--nx", type=int, default=117)
    parser.add_argument("--nz", type=int, default=118)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args(argv)
    import cupy as cp
    import numpy as np
    import woof
    from woof.config import soil_layer_count
    from woof.core.dycore import step
    from woof.io.restart import write_restart
    from woof.io.wrfout import WrfoutWriter, state_frame, wrf_physics_selector_attrs
    from tools.les_throughput import _case
    args.outdir.mkdir(parents=True, exist_ok=True)
    cfg, state = _case(args.nx, args.nz, 120.0, 0.6, 4000.0, "full")
    for _ in range(args.steps):
        step(state, cfg)
    cp.cuda.Device().synchronize()
    frame = state_frame(state, include_diagnostic_pressure=True)
    valid = "2012-06-02_18:02:00"
    attrs = {"MAP_PROJ": np.int32(0), "DT": np.float32(cfg.dt), **wrf_physics_selector_attrs(cfg)}
    history = args.outdir / f"wrfout_d01_{valid}"
    with WrfoutWriter(history, nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx, dy=cfg.dy, global_attrs=attrs,
                      field_schema=frame, soil_layers=soil_layer_count(cfg)) as writer:
        writer.write_frame(valid, frame)
    restart = write_restart(args.outdir / "gpuwmrst.npz", state, cfg)
    digest = hashlib.sha256()
    with np.load(restart, allow_pickle=False) as data:
        for key in sorted(data.files):
            if key != "__gpuwm_restart_header__":
                digest.update(key.encode())
                digest.update(np.ascontiguousarray(data[key]).tobytes())
    import netCDF4
    fields = hashlib.sha256()
    with netCDF4.Dataset(history) as ds:
        ds.set_auto_maskandscale(False)
        for name in sorted(ds.variables):
            fields.update(name.encode())
            fields.update(np.ascontiguousarray(ds.variables[name][...]).tobytes())
        attributes = {name: str(ds.getncattr(name)) for name in ds.ncattrs()}
    record_attrs = hashlib.sha256(json.dumps(attributes, sort_keys=True).encode()).hexdigest()
    record = {"woof": woof.__version__, "gpuwm_file": woof.__file__,
              "history_fields_sha256": fields.hexdigest(), "history_attributes_sha256": record_attrs,
              "shape": [args.nx, args.nx, args.nz], "steps": args.steps,
              "history_sha256": hashlib.sha256(history.read_bytes()).hexdigest(),
              "restart_arrays_sha256": digest.hexdigest(),
              "device": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
              "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    (args.outdir / "default-identity.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

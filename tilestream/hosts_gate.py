"""The ranked domain on several hosts against the same split on one host, in seconds.

``python -m tilestream.hosts_gate --hosts local0:0,local1:0 --out a.json`` builds
the rank gate's synthetic forced domain (:mod:`tilestream.ranks_gate`, the same
seeded fixture on every host), steps it with its ranks on the hosts named, and
writes one sha256 per host-store member after the last step.  The same command
with ``--ids 0,0`` (no hosts) is the one-host split it must equal, member for
member.  ``local<N>`` hosts are virtual hosts on this machine whose halos still
take NCCL's network path.

What it covers: the post-step exchange, the per-RK-stage exchange, the
radiation halo and its agreement, the WRF CFL fold of the adaptive clock, the
stability fold, the frame downloads and the drain that joins the host stores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def _digest(store):
    import numpy as np
    return {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for key, value in sorted(store.items())}


def run(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tilestream.hosts_gate")
    parser.add_argument("--hosts", default=None)
    parser.add_argument("--ids", default=None, help="one-host cards, e.g. 0,0")
    parser.add_argument("--grid", default="1x2")
    parser.add_argument("--rung", default="lean", choices=("lean", "mynn"))
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--ny", type=int, default=104)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--downloads", type=int, default=3,
                        help="frame downloads of every member, evenly through the run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    import cupy as cp
    import numpy as np
    from types import SimpleNamespace
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream import ranks_gate

    gy, gx = (int(v) for v in args.grid.lower().split("x"))
    if args.hosts:
        options = DeviceOptions(count=gy * gx, grid=(gy, gx), hosts=args.hosts)
    else:
        ids = tuple(int(v) for v in (args.ids or "0,0").split(","))
        options = DeviceOptions(count=gy * gx, grid=(gy, gx), ids=ids)
    if args.hosts:
        from woof.core import multihost
        multihost.begin(options, runner_argv=list(sys.argv[1:] if argv is None else argv),
                        outdir=args.out, module="tilestream.hosts_gate")
    else:
        # The one-host arm imports nothing of the multi-host code, so the
        # published wheel runs it too (the unchanged-without-hosts check).
        multihost = None
    try:
        cp.cuda.Device((options.local_device_ids() if args.hosts
                        else options.device_ids())[0]).use()
        cfg = ranks_gate.config(args.nx, args.ny, rung=args.rung)
        _state, bundle = ranks_gate.fixture(cfg)
        del _state
        clock = ranks_gate._clock(cfg)
        decision = streaming.ranked_decision(
            cfg, options, max_map_factor=streaming.StreamedDomain.maximum_map_factor(
                SimpleNamespace(_state=None, _geography=bundle.geography)),
            stage_exchange=True)
        streamed = ranks_gate.make_ranked(bundle, cfg, decision, options, clock, "threads")
        run_ = streamed.tiled_run
        every = max(1, args.steps // max(1, args.downloads))
        frames = []
        started = time.perf_counter()
        for index in range(args.steps):
            clock.step_ticks = int(round(cfg.dt * clock.tick_den))
            clock.dt_fp32 = np.float32(cfg.dt)
            if clock.lbc_reset_due():
                clock.mark_force()
            clock.prepare_step()
            streamed(None, cfg)
            clock.advance()
            if (index + 1) % every == 0:
                names = run_.download(list(run_.raw_store.keys()))
                run_.wait_downloads(run_.pending_downloads())
                frames.append(dict(step=index + 1, members=len(names),
                                   digest=hashlib.sha256(json.dumps(
                                       _digest({k: run_.raw_store[k] for k in names}),
                                       sort_keys=True).encode()).hexdigest()))
        store = run_.store
        result = dict(hosts=args.hosts, ids=None if args.hosts else list(options.device_ids()),
                      grid=[gy, gx], steps=args.steps, rung=args.rung, nx=args.nx, ny=args.ny,
                      seconds=round(time.perf_counter() - started, 2),
                      frames=frames, members=_digest(store),
                      devices_report=run_.devices_report())
        run_.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, sort_keys=True, default=repr))
        print(f"hosts_gate: {len(result['members'])} members, {args.steps} steps, "
              f"{result['seconds']} s -> {args.out}", flush=True)
    except BaseException:
        if multihost is not None:
            multihost.end(failed=True)
        raise
    codes = {} if multihost is None else multihost.end()
    if any(code != 0 for code in codes.values()):
        print(f"hosts_gate: other hosts ended with {codes}", file=sys.stderr)
        return 1
    return 0


def compare(a: Path, b: Path) -> int:
    left, right = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    keys = sorted(set(left["members"]) | set(right["members"]))
    differ = [k for k in keys if left["members"].get(k) != right["members"].get(k)]
    frames = [(x["step"], x["digest"] == y["digest"])
              for x, y in zip(left["frames"], right["frames"])]
    print(json.dumps(dict(members=len(keys), differ=differ, frames=frames), indent=1))
    return 0 if not differ and all(ok for _s, ok in frames) else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        raise SystemExit(compare(sys.argv[2], sys.argv[3]))
    raise SystemExit(run())

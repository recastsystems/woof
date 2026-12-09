"""Differentiate one recorded physical surface-flux forecast against METAR T2 and Td2.

Run under one allocated GPU with the native library preloaded. A fresh recording
at each distinct parameter vector binds the exact primal trajectory. A shared
fixed soil feature has no dependence on the evolving forecast state.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
import time
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from .bowen import basis, flux_table
from woof.hex.ad.tempo_image import check_tempo_library
from woof.hex.ad.torch_reverse import Reverse, _f32_view, _lib
from woof.hex.torch_bridge.autograd import run_window
from woof.hex.torch_bridge.engine import WindowSpec
from netCDF4 import Dataset
from .station_loss import match, read_mask, station_loss
from .station_provenance import station_context

FLUX = ("hfx", "lh", "qfx")
DIAG = ("t2m", "q2", "surface_pressure")


class Alloc(C.Structure):
    _fields_ = [
        ("id", C.c_uint64),
        ("bytes", C.c_uint64),
        ("primal", C.c_uint64),
        ("shadow", C.c_uint64),
        ("flags", C.c_uint32),
        ("scale_exp", C.c_int32),
    ]


def plan_maps(plan, addresses, steps, cells):
    cat = json.loads((plan / "catalog-a.json").read_text())["allocations"]
    diag = {}
    for field, ptr in addresses["diagnostic_device_addresses"].items():
        hits = [
            a
            for a in cat
            if a.get("recorded_base") is not None
            and a.get("memory") == "device"
            and a["recorded_base"] <= ptr
            and ptr + cells * 4 <= a["recorded_base"] + a["bytes"]
            and steps + 1 in a["boundary_live_steps"]
        ]
        if len(hits) != 1:
            raise ValueError(f"{field} matched {len(hits)} live allocations at the forecast endpoint")
        a = hits[0]
        diag[field] = (a["id"], ptr - a["recorded_base"])
    encoded = json.loads((plan / "plan.json").read_text())
    launches = []
    for frame in encoded["cadence"][:steps]:
        ops = [
            op
            for block in frame
            for op in encoded["blocks"][block]
            if op.get("function") == "external_tendency_f32"
        ]
        sources = []
        for op in ops:
            n, src, _ = op["arguments"]
            if int.from_bytes(bytes.fromhex(n["bytes_hex"]), "little") != cells:
                raise ValueError("surface flux slot count differs from mesh")
            sources.append((src["target"]["allocation"], src["target"].get("offset", 0)))
        if len(sources) != 3:
            raise ValueError(f"expected three independent surface flux adds per step, found {sources}")
        launches.append(sources)
    if len({s for row in launches for s in row}) != 3 * steps:
        raise ValueError("each time and field requires an independent table slice for per-step gradients")
    return diag, launches


class Bowen(torch.nn.Module):
    input_fields = ()
    slot_fields = FLUX

    def __init__(self, inputs, weights):
        super().__init__()
        self.register_buffer("inputs", inputs)
        self.weights = torch.nn.Parameter(torch.as_tensor(weights, dtype=torch.float32))

    def forward(self, _):
        return dict(zip(FLUX, flux_table(self.weights, self.inputs).unbind(0)))


class RecordedForecast:
    xp = cp
    dtype = np.float32
    slot_fields = FLUX

    def __init__(self, args, history, addresses, receipt):
        self.args = args
        self.history = history
        self.ncol = addresses["n_cells"]
        self.nz = 1
        self.steps = receipt["steps"]
        self.diag, self.sources = plan_maps(args.plan, addresses, self.steps, self.ncol)
        self.saved = np.load(args.flux, allow_pickle=False)
        self.lib = _lib(args.lib)
        check_tempo_library(json.loads(args.manifest.read_text()), self.lib)
        self.session = None
        self.proof = {}

    def close(self):
        if self.session:
            self.lib.hexad_close(self.session)
            self.session = None

    def run_forward(self, window, callback, record=True):
        # Validate the actual torch-generated words against the table in the physical record.
        for k in range(self.steps):
            fields = callback(k, {})
            for n, key in enumerate(FLUX):
                if not np.array_equal(
                    cp.asnumpy(fields[key]).view(np.uint32), self.saved[k, n].view(np.uint32)
                ):
                    raise ValueError(f"slot table differs from PyTorch at step {k} field {key}")
        args, lib = self.args, self.lib
        lib.hexad_open.argtypes = [C.c_char_p] * 5
        lib.hexad_open.restype = C.c_void_p
        lib.hexad_close.argtypes = [C.c_void_p]
        lib.hexad_forward_check.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64)]
        lib.hexad_alloc_table.argtypes = [C.c_void_p, C.POINTER(Alloc), C.c_size_t, C.POINTER(C.c_size_t)]
        os.environ["AD_SLOT_ALLOCS"] = ",".join(map(str, sorted({s[0] for row in self.sources for s in row})))
        store = args.out / "bstore"
        store.mkdir()
        empty = args.out / "empty-am"
        empty.mkdir()
        opts = {
            "steps": self.steps,
            "device": 0,
            "context": "primary",
            "bstore": str(store),
            "alloc_map_dir": str(empty),
            "boundary_ram_gib": args.boundary_ram_gib,
            "device_anchors": False,
            "local_topology": True,
            "mesh_constants": True,
        }
        self.session = lib.hexad_open(
            *(os.fsencode(v) for v in (args.plan, args.kernels, args.bundle, args.manifest)),
            json.dumps(opts).encode(),
        )
        if not self.session:
            raise RuntimeError(lib.hexad_last_error())
        self.rev = Reverse(self.session, lib=lib)
        eq, diff = C.c_uint64(), C.c_uint64()
        rc = lib.hexad_forward_check(self.session, C.byref(eq), C.byref(diff))
        if rc or eq.value != self.steps or diff.value:
            raise RuntimeError(
                f"replay mismatch {eq.value}/{self.steps}, {diff.value}: {lib.hexad_last_error()}"
            )
        count = C.c_size_t()
        if lib.hexad_alloc_table(self.session, None, 0, C.byref(count)):
            raise RuntimeError(lib.hexad_last_error())
        table = (Alloc * count.value)()
        if lib.hexad_alloc_table(self.session, table, count.value, C.byref(count)):
            raise RuntimeError(lib.hexad_last_error())
        allocs = {a.id: a for a in table}
        self.endpoint = {}
        for field in DIAG:
            ident, offset = self.diag[field]
            a = allocs[ident]
            if not a.primal or offset + self.ncol * 4 > a.bytes:
                raise ValueError(f"invalid terminal span for {field}")
            arr = _f32_view(cp, a.primal + offset, self.ncol * 4, self)
            physical = self.history[field]
            live = cp.asnumpy(arr)
            mismatch = np.count_nonzero(live.view(np.uint32) != physical.view(np.uint32))
            if mismatch:
                maximum = np.max(np.abs(live.astype(np.float64) - physical))
                raise ValueError(f"terminal {field} differs in {mismatch} cells, maximum {maximum}")
            self.endpoint[field] = arr.copy()
        self.proof.update(
            replay_equal=eq.value,
            replay_diff=diff.value,
            checked_terminal_cells=self.ncol,
            diagnostic_spans=self.diag,
        )

    def state(self):
        return self.endpoint

    def reverse_window(self, boundary):
        self.rev.init(None)
        for f, g in boundary[self.steps].items():
            a, off = self.diag[f]
            view = self.rev.shadow(a, off, self.ncol * 4)
            view[:] += g
        cp.cuda.runtime.deviceSynchronize()
        slots = [None] * self.steps
        for k in reversed(range(self.steps)):
            tap = self.args.out / f"slot-{k}"
            tap.mkdir()
            os.environ["AD_SLOT_DIR"] = str(tap)
            self.rev.step()
            fields = {}
            for field, (a, off) in zip(FLUX, self.sources[k]):
                raw = np.fromfile(tap / f"slot-{a}-{off}.f32", dtype="<f4")
                if raw.shape != (self.ncol,) or not np.isfinite(raw).all():
                    raise ValueError(f"invalid reverse tap for {field} step {k}")
                fields[field] = cp.asarray(raw)
            slots[k] = fields
        return slots


def main():
    p = argparse.ArgumentParser()
    for name in (
        "plan",
        "flux",
        "addresses",
        "history",
        "init",
        "obs",
        "lib",
        "kernels",
        "bundle",
        "manifest",
        "out",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--training-cloud-onset-tape", type=Path,
                   help="Physical onset decision directory captured at these weights and initial conditions")
    p.add_argument("--station-mask", type=Path, help="Boolean NumPy array with the fixed station-cell support")
    p.add_argument("--weights", type=float, nargs=2, default=(0.0, 0.0))
    p.add_argument(
        "--boundary-ram-gib",
        type=float,
        default=8.0,
        help="Host RAM for trajectory boundaries before spilling to the run's bstore",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    receipt = json.loads((args.plan / "record-receipt.json").read_text())
    tape_sha = None
    if args.training_cloud_onset_tape:
        from .onset_manifest import bind_tape
        args.manifest, tape_sha = bind_tape(args.manifest, args.training_cloud_onset_tape, receipt,
                                            args.flux, receipt["steps"], args.out)
    with Dataset(args.history) as ds:
        history = {f: np.asarray(ds[f][0, :], dtype=np.float32) for f in DIAG}
    engine = RecordedForecast(args, history, json.loads(args.addresses.read_text()), receipt)
    mask, mask_sha = read_mask(args.station_mask)
    rows = match(args.init, args.obs, cell_mask=mask)
    context = station_context(args.plan, receipt, args.init, rows, mask_sha)
    model = Bowen(basis(args.init), args.weights).cuda()
    prepared = time.monotonic()
    try:
        result = run_window(
            engine,
            model,
            WindowSpec(str(args.init), 0, engine.steps),
            boundaries=[engine.steps],
            out_fields=DIAG,
            form="v0",
            keep="graph",
        )
        loss = station_loss(result.states[engine.steps], rows)
        loss.backward()
        torch.cuda.synchronize()
        grad = model.weights.grad.detach().cpu().numpy()
        if not np.isfinite(grad).all() or not np.any(grad):
            raise ValueError(f"station gradient invalid: {grad}")
        (args.out / "result.json").write_text(
            json.dumps(
                dict(
                    **engine.proof,
                    training_cloud_onset_sha256=tape_sha,
                    **context,
                    weights=args.weights,
                    loss=float(loss.detach()),
                    gradient=grad.tolist(),
                    step_s=time.monotonic() - start,
                    prepare_s=prepared - start,
                    open_replay_check_s=result.timings.forward,
                    native_backward_s=result.timings.reverse,
                    network_s=result.timings.network,
                    record_s=receipt["wall_s"]["total"],
                    record_breakdown=receipt["wall_s"],
                    mynn_image_sha256=[
                        hashlib.sha256((args.bundle / "p3" / f"rel.{i}.cubin").read_bytes()).hexdigest()
                        for i in range(3)
                    ],
                ),
                indent=2,
            )
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()

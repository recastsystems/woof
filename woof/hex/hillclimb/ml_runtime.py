# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfs_v17 rate injection after physics multipliers. Fixed columns are encoded once."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from . import ml
from .bench_common import sha256_file, write_json


def features(init, grid):
    from ..torch_bridge.column_features import column_features
    return column_features(Path(init), Path(grid))


def column_arrays(path):
    """Read numeric arrays only. Reject extra data and incompatible heads before running a forecast."""
    layers = {"fc1": (64, 31), "fc2": (64, 64), "head_th": (10, 64), "head_qv": (10, 64),
              "ln1": (64,), "ln2": (64,)}
    shapes = {name + "." + key: shape if key == "weight" else shape[:1]
              for name, shape in layers.items() for key in ("weight", "bias")}
    with np.load(path, allow_pickle=False) as data:
        if (set(data.files) != {"schema", *shapes} or len(data.files) != len(shapes) + 1 or
                str(data["schema"]) != "gpuwm.column-tendency/v1"):
            raise ValueError("expected only column-tendency/v1 weights and schema")
        out = {}
        for name, shape in shapes.items():
            x = data[name]
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"invalid learned parameter {name}")
            out[name] = x
    return out


def column_rates(xp, inputs, weights, levels, caps, scale):
    """Inference for the bridge residual MLP. Production passes CuPy, NumPy is the unit-test referee."""
    params = {k: xp.asarray(v) for k, v in weights.items()}

    def linear(x, name):
        return x @ params[name + ".weight"].T + params[name + ".bias"]

    def block(x, i):
        v = linear(x, "fc" + i)
        v = (v - v.mean(1, keepdims=True)) / xp.sqrt(v.var(1, keepdims=True) + 1.e-5)
        v = v * params["ln" + i + ".weight"] + params["ln" + i + ".bias"]
        return v / (1 + xp.exp(-v))

    hidden = block(xp.asarray(inputs), "1")
    hidden += block(hidden, "2")
    rates = {}
    for field, head in (("theta", "head_th"), ("qv", "head_qv")):
        values = xp.tanh(linear(hidden, head))
        rates[field] = xp.zeros((levels, len(inputs)), dtype=xp.float32)
        rates[field][:10] = caps[field] * xp.clip(scale * values.T, -1., 1.)
    return rates


def _column_blas():
    """Resolve a missing Linux cuBLAS soname from the matching installed NVIDIA wheel."""
    import ctypes
    import importlib
    from importlib import metadata
    import re
    import sys

    if not sys.platform.startswith("linux"):
        return None
    module = "cupy_backends.cuda.libs.cublas"
    try:
        importlib.import_module(module)
        return None
    except ImportError as exc:
        # CuPy can be on sys.path via a .pth while the CUDA runtime is outside the active prefix.
        match = re.match(r"(libcublas(?:Lt)?[.]so[.](12|13)):", str(exc))
        if match is None:
            raise
        soname, major = match.groups()
        for name in (f"nvidia-cublas-cu{major}", "nvidia-cublas"):
            try:
                dist = metadata.distribution(name)
            except metadata.PackageNotFoundError:
                continue
            for item in dist.files or ():
                if item.name != soname or item.parts[:1] != ("nvidia",):
                    continue
                path = dist.locate_file(item)
                if path.is_file():
                    handle = ctypes.CDLL(str(path))
                    importlib.import_module(module)
                    return handle
        raise ImportError(f"column correction requires {soname}. Install the matching CUDA "
                          "extra or expose the NVIDIA wheel's library directory to the worker") from exc


class Correction:
    def __init__(self, text):
        self.cfg = json.loads(text)
        self._blas = _column_blas() if self.cfg["architecture"] == ml.COLUMN else None
        self.step = 0
        self.column = None
        self.live = None

    def _load(self, cp, dt):
        cfg = self.cfg
        path = Path(cfg["weights"])
        if sha256_file(path) != cfg["weights_sha256"]:
            raise ValueError("registered weights changed before forecast")
        if cfg["architecture"] == ml.COLUMN:
            x, levels = features(cfg["init"], cfg["grid"])
            self.column = column_rates(cp, x, column_arrays(path), levels, cfg["caps"], cfg["scale"])
        else:
            from ..ad.learned_correction import LearnedCorrection
            self.live = LearnedCorrection(path, cfg["init"], arch=cfg["architecture"], scale=cfg["scale"],
                                          dt_seconds=dt)

    def _live_rates(self, cp, backend, atmosphere, names, dt):
        from ..ad.external_tendency import StateView
        from ..cuda_physics_prep_v841 import prepare_mpas_to_phys_cuda_v841

        cols = prepare_mpas_to_phys_cuda_v841(atmosphere, scalar_names=names, geometry=backend._prep_geometry,
                                              kernel_cache=backend._kernel_cache, post_rk_wsm6=False)
        values = {"theta_m": atmosphere.saved.theta_m, "rho_zz": atmosphere.state.rho,
                  "qv": atmosphere.state.scalars[names.index("qv")], "u_zonal": cols.u_p, "u_meridional": cols.v_p}
        nz, nc = values["theta_m"].shape
        state = StateView(values, ncol=nc, nz=nz, dt=dt, k=self.step)
        predicted = self.live(self.step, state)
        return {k: cp.clip(cp.from_dlpack(v), -self.cfg["caps"][k], self.cfg["caps"][k]) for k, v in predicted.items()}

    def apply(self, raw, backend, *, atmosphere, scalar_names, dt, **unused):
        import cupy as cp

        if self.cfg["duration_steps"] and self.step >= self.cfg["duration_steps"]:
            return raw
        if self.step == 0:
            self._load(cp, dt)
        rates = self.column if self.column is not None else self._live_rates(cp, backend, atmosphere, scalar_names, dt)
        if any(v.shape != raw.dtheta.shape for v in rates.values()):
            raise ValueError("ML rate shape differs from the forecast column layout")
        scalars = dict(raw.dscalars)
        scalars["qv"] = scalars["qv"] + rates["qv"]
        result = replace(raw, dtheta=raw.dtheta + rates["theta"], dscalars=scalars,
                         du=raw.du + rates["u"] if "u" in rates else raw.du,
                         dv=raw.dv + rates["v"] if "v" in rates else raw.dv)
        if self.step == 0:
            peaks = {k: float(cp.max(cp.abs(v))) for k, v in rates.items()}
            if not all(np.isfinite(v) for v in peaks.values()):
                raise ValueError("nonfinite ML correction on the first forecast step")
            applied = {k: self.cfg[k] for k in ("architecture", "weights_sha256", "manifest_sha256", "duration_steps")}
            write_json(Path(self.cfg["evidence"]), {**applied, "first_step_max_abs": peaks,
                                                    "shape": list(raw.dtheta.shape), "dt_s": float(dt)})
        self.step += 1
        return result

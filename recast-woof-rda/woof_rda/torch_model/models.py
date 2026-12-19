"""The forecast-model protocol, and the loader for models with a WeatherNext 2-style feature extractor.

A model is anything with a ``schema`` (``StateSchema``), ``n_history`` (how many earlier frames one step conditions on)
and ``step(state, valid_time_s, history=None) -> state``: torch tensors in, torch tensors out, on the card, with the
autograd graph kept (no detach, no array conversion inside). History, static fields, clock forcings and the noise are
bound inside the model; ``history`` passed to ``step`` replaces the bound frames for that call (a rollout passes its own
earlier states). WOOF-RDA differentiates ``step`` with torch's own autograd: the model's adjoint is its backward.

``CallableModel`` wraps any Python callable as such a model. ``FeatureExtractorModel`` loads a Hugging Face
Transformers model by the table row's class names and reads keys, levels, grid and time step from the model's own
feature extractor (its channel layout). WeatherNext 2 is two rows of that table.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .schema import StateSchema, dynamic_keys_from_layout, model_row


def _torch():
    try:
        import torch
    except ImportError as exc:  # the extra is not installed
        raise ImportError("woof rda torch-4dvar needs PyTorch: pip install \"recast-woof-rda[torch]\"") from exc
    return torch


def deterministic_torch(on: bool = True) -> bool:
    """Torch's deterministic algorithms (the backward's scatter-adds sorted instead of atomic; cuBLAS with a fixed
    workspace), so two evaluations of the gradient give the same bits. The cuBLAS setting must come before the first
    matrix product on the card: call this before the model is loaded. Returns whether the mode is on."""
    import os

    torch = _torch()
    if on:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(bool(on))
    return bool(torch.are_deterministic_algorithms_enabled())


def _nullcontext():
    import contextlib

    return contextlib.nullcontext()


CHECKPOINT_ROWS = 262144


def _checkpoint_forward(module, split: Optional[Dict[str, int]] = None, concat: Sequence[int] = (0,),
                        rows: int = CHECKPOINT_ROWS) -> None:
    """Recompute ``module`` in the backward (torch.utils.checkpoint, non-reentrant) whenever a graph is being built.

    With ``split`` ({argument name: axis}), the module is a row-wise map along those axes (grid points or edges): it
    is called on ``rows`` rows at a time, each piece checkpointed on its own, and the outputs are joined along the
    second-to-last axis (tuple outputs: the items in ``concat``; the others come from the last piece). The backward
    then holds one piece's activations at a time, not the whole grid's.
    """
    torch = _torch()
    import inspect
    from torch.utils.checkpoint import checkpoint

    forward = module.forward
    signature = inspect.signature(forward)

    def call(*args, **kwargs):
        return forward(*args, **kwargs)

    def wrapped(*args, **kwargs):
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        n = None
        if split:
            bound = signature.bind(*args, **kwargs)
            for name, axis in split.items():
                value = bound.arguments.get(name)
                if value is not None:
                    n = int(value.shape[axis])
                    break
        if n is None or n <= rows:
            return checkpoint(call, *args, use_reentrant=False, **kwargs)
        joined, out = {}, None
        for start in range(0, n, rows):
            m = min(rows, n - start)
            bound = signature.bind(*args, **kwargs)
            for name, axis in split.items():
                value = bound.arguments.get(name)
                if value is not None:
                    if int(value.shape[axis]) != n:
                        raise ValueError(f"{type(module).__name__}: {name} has {value.shape[axis]} rows, not {n}")
                    bound.arguments[name] = value.narrow(axis, start, m)
            out = checkpoint(call, *bound.args, use_reentrant=False, **bound.kwargs)
            items = {None: out} if isinstance(out, torch.Tensor) else {i: out[i] for i in concat}
            for i, piece in items.items():
                # Each piece goes straight into the joined output, so the whole output exists once, not twice.
                if i not in joined:
                    joined[i] = piece.new_empty((*piece.shape[:-2], n, piece.shape[-1]))
                joined[i][..., start:start + m, :] = piece
        if isinstance(out, torch.Tensor):
            return joined[None]
        last = list(out)
        for i in concat:
            last[i] = joined[i]
        return type(out)(last)

    module.forward = wrapped


def _hub_commit(name: str, revision: str, local_files_only: bool) -> Optional[str]:
    """The Hub commit a revision resolved to (the snapshot folder of the cached config)."""
    try:
        from transformers.utils import cached_file

        path = Path(cached_file(name, "config.json", revision=revision, local_files_only=bool(local_files_only)))
        return path.parent.name if path.parent.parent.name == "snapshots" else None
    except Exception:
        return None


class CallableModel:
    """Any PyTorch forecast step as a WOOF-RDA model.

    ``fn(frames, valid_time_s) -> state``: ``frames`` is the list of the ``n_history`` earlier frames then the state
    (oldest first), each a dictionary of the schema's dynamic keys as torch tensors on ``device``; static fields are in
    ``self.static``. ``fn`` must keep the autograd graph (no detach, no NumPy inside).
    """

    def __init__(self, fn: Callable[[List[Mapping[str, Any]], int], Dict[str, Any]], schema: StateSchema, *,
                 n_history: int = 1, static: Optional[Mapping[str, Any]] = None,
                 history: Optional[Sequence[Mapping[str, Any]]] = None, name: str = "callable",
                 device: str = "cpu", dtype: Any = None):
        torch = _torch()
        self.fn = fn
        self.schema = schema
        self.n_history = int(n_history)
        self.name = name
        self.device = torch.device(device)
        self.dtype = dtype if dtype is not None else torch.float32
        self.static: Dict[str, Any] = {}
        self.history: Optional[List[Dict[str, Any]]] = None
        self.bind(static=static, history=history)

    def bind(self, *, static: Optional[Mapping[str, Any]] = None, history: Optional[Sequence[Mapping[str, Any]]] = None):
        torch = _torch()
        if static is not None:
            self.static = {k: torch.as_tensor(np.asarray(static[k]) if not hasattr(static[k], "detach") else static[k],
                                              dtype=self.dtype, device=self.device) for k in self.schema.static_keys}
        if history is not None:
            self.history = [self.prepare(h) for h in history]
        return self

    def prepare(self, frame: Mapping[str, Any]) -> Dict[str, Any]:
        torch = _torch()
        return {k: torch.as_tensor(frame[k], dtype=self.dtype, device=self.device) for k in self.schema.dynamic_keys}

    def restore_missing(self, frame: Mapping[str, Any]) -> Dict[str, Any]:
        return dict(frame)

    def step(self, state: Mapping[str, Any], valid_time_s: int, history: Optional[Sequence[Mapping[str, Any]]] = None):
        hist = list(history) if history is not None else self.history
        if hist is None or len(hist) != self.n_history:
            raise ValueError(f"the model conditions on {self.n_history} earlier frame(s): bind them or pass history")
        out = self.fn(list(hist) + [state], int(valid_time_s))
        return {k: out[k] for k in self.schema.dynamic_keys}

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "loader": "callable", "n_history": self.n_history,
                "dtype": str(self.dtype).replace("torch.", "")}


class FeatureExtractorModel:
    """A Transformers weather model whose feature extractor has the WeatherNext 2 interface (``input_channel_layout``,
    ``target_channel_layout``, ``normalize``, the residual statistics), loaded by its table row.

    The noise vector of a functional generative network is one fixed standard-normal draw (``noise_seed``), the same
    at every step and every iteration: one deterministic member. Fields the extractor fills where they are missing
    (sea-surface temperature over land) are filled the same way in the state and kept filled after each step, so the
    network sees what the extractor would give it; ``restore_missing`` puts the missing values back for output.
    """

    def __init__(self, name: str, *, revision: Optional[str] = None, device: str = "cuda", noise_seed: int = 0,
                 gradient_checkpointing: bool = False, local_files_only: bool = False, deterministic: bool = True,
                 offload_activations: bool = False, checkpoint_rows: int = CHECKPOINT_ROWS):
        torch = _torch()
        import os

        # Transformers swaps some layers for compiled kernels it downloads from the Hub when the `kernels` package is
        # present (in training mode, which gradient checkpointing uses): other code and other arithmetic than the
        # model's own. Off unless the caller set USE_HUB_KERNELS.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        self.hub_kernels = os.environ["USE_HUB_KERNELS"]
        import transformers

        self.deterministic = deterministic_torch(deterministic)

        row = model_row(name)
        if row.get("loader") != "transformers-feature-extractor":
            raise ValueError(f"model {name!r}: loader {row.get('loader')!r} is not the feature-extractor loader")
        self.row = row
        self.name = row["name"]
        self.revision = revision or "main"
        kw: Dict[str, Any] = {"revision": self.revision, "local_files_only": bool(local_files_only)}
        model_cls = getattr(transformers, row["model_class"])
        fx_cls = getattr(transformers, row["extractor_class"])
        self.fx = fx_cls.from_pretrained(self.name, **kw)
        self.commit = _hub_commit(self.name, self.revision, bool(local_files_only))
        self.model = model_cls.from_pretrained(self.name, **kw).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        if self.gradient_checkpointing:
            # The layers checkpoint only in training mode; the network has no dropout or batch statistics
            # (attention_dropout 0, layer norms), so training mode changes no arithmetic.
            if float(getattr(self.model.config, "attention_dropout", 0.0) or 0.0) != 0.0:
                raise ValueError("gradient checkpointing needs a model with no dropout")
            if hasattr(self.model, "activation_checkpointing_enable"):
                self.model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            else:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.train()
            # The row's other large modules (the grid encoder and the grid-mesh exchanges at full grid size) are
            # recomputed in the backward too: only their inputs are kept.
            # Those that map rows (grid points, edges) one by one are recomputed checkpoint_rows rows at a time.
            for entry in row.get("checkpoint_modules", []):
                entry = {"module": entry} if isinstance(entry, str) else entry
                _checkpoint_forward(self.model.get_submodule(entry["module"]), entry.get("split"),
                                    entry.get("concat", (0,)), int(checkpoint_rows))
        self.checkpoint_modules = ([e if isinstance(e, str) else e["module"] for e in row.get("checkpoint_modules", [])]
                                   if self.gradient_checkpointing else [])
        self.checkpoint_rows = int(checkpoint_rows) if self.gradient_checkpointing else None
        # Saved activations in pinned host memory, brought back for the backward.
        self.offload_activations = bool(offload_activations)
        self.device = torch.device(device)
        self.dtype = next(self.model.parameters()).dtype
        fx = self.fx
        level, surface = dynamic_keys_from_layout(fx.input_variables, fx.target_variables, fx.static_variables,
                                                  fx.forcing_variables, fx.global_variables, fx.atmospheric_variables)
        self.schema = StateSchema(
            level_keys=level, surface_keys=surface, static_keys=tuple(fx.static_variables),
            levels_hpa=tuple(float(p) for p in fx.pressure_levels),
            lat_deg=fx.latitudes.numpy().astype(np.float64), lon_deg=fx.longitudes.numpy().astype(np.float64),
            time_step_s=int(fx.time_step_hours) * 3600,
        )
        self.schema.check()
        self.n_history = int(fx.num_input_timesteps) - 1
        gen = torch.Generator(device="cpu").manual_seed(int(noise_seed))
        self.noise_seed = int(noise_seed)
        self.noise = torch.randn(1, int(fx.noise_channels), generator=gen, dtype=torch.float32).to(self.device)
        self.mask = fx.attention_mask.to(self.device) if getattr(fx, "attention_mask", None) is not None else None
        self.fill = {k: float(v) for k, v in (fx.nan_fill_values or {}).items() if k in self.schema.dynamic_keys}
        self.missing: Dict[str, Any] = {}
        self.static: Dict[str, Any] = {}
        self.history: Optional[List[Dict[str, Any]]] = None

    # -- binding -------------------------------------------------------------------------------------------------
    def bind(self, *, static: Optional[Mapping[str, Any]] = None, history: Optional[Sequence[Mapping[str, Any]]] = None):
        torch = _torch()
        if static is not None:
            self.static = {k: torch.as_tensor(static[k], dtype=torch.float32, device=self.device)
                           for k in self.schema.static_keys}
        if history is not None:
            hist = [dict(h) for h in history]
            for k in self.fill:
                miss = torch.isnan(torch.as_tensor(hist[-1][k]))
                self.missing[k] = miss.to(self.device)
            self.history = [self.prepare(h) for h in hist]
        return self

    def prepare(self, frame: Mapping[str, Any]) -> Dict[str, Any]:
        """The frame on the card in the model's dtype, with missing values filled as the extractor fills them."""
        torch = _torch()
        out = {}
        for k in self.schema.dynamic_keys:
            t = torch.as_tensor(frame[k], dtype=self.dtype, device=self.device)
            if k in self.fill:
                t = torch.nan_to_num(t, nan=self.fill[k])
            out[k] = t
        return out

    def restore_missing(self, frame: Mapping[str, Any]) -> Dict[str, Any]:
        torch = _torch()
        out = dict(frame)
        for k, m in self.missing.items():
            out[k] = torch.where(m, torch.full_like(out[k], float("nan")), out[k])
        return out

    # -- the step ------------------------------------------------------------------------------------------------
    def step(self, state: Mapping[str, Any], valid_time_s: int, history: Optional[Sequence[Mapping[str, Any]]] = None):
        torch = _torch()
        hist = list(history) if history is not None else self.history
        if hist is None or len(hist) != self.n_history:
            raise ValueError(f"the model conditions on {self.n_history} earlier frame(s): bind them or pass history")
        if not self.static:
            raise ValueError("bind the static fields first")
        frames = list(hist) + [state]
        return self._decode(self._predict(frames, valid_time_s), frames[-1])

    def _predict(self, frames: Sequence[Mapping[str, Any]], valid_time_s: int):
        """The network's normalised prediction valid at ``valid_time_s`` from ``frames`` (oldest first, one model
        step apart, the last one step before ``valid_time_s``). Each input frame carries the clock variables of its own
        valid time, as the extractor's ``advance_state`` stamps them; the forcings are the predicted time's."""
        torch = _torch()
        st: Dict[str, Any] = {k: torch.stack([f[k] for f in frames], dim=1) for k in self.schema.dynamic_keys}
        st.update(self.static)
        n = len(frames)
        dt = int(self.schema.time_step_s)
        times = torch.tensor([int(valid_time_s) - (n - i) * dt for i in range(n)], dtype=torch.int64)
        for k, v in self.fx.compute_forcings(times).items():
            if k in self.fx.input_variables and k not in st:
                st[k] = v[None]                       # [1, frames] or [1, frames, longitudes]
        inputs = self.fx(st, seconds_since_epoch=torch.tensor([int(valid_time_s)], dtype=torch.int64),
                         device=self.device, noise=self.noise, attention_mask=self.mask)
        offload = self.offload_activations and torch.is_grad_enabled()
        with (torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else _nullcontext()):
            out = self.model(grid_features=inputs["grid_features"].to(self.dtype),
                             global_features=inputs["global_features"].to(self.dtype),
                             attention_mask=inputs["attention_mask"], noise=inputs["noise"].to(self.dtype))
        return out.prediction

    def _decode(self, prediction, last: Mapping[str, Any]) -> Dict[str, Any]:
        """The extractor's ``postprocess_forecasts`` for the dynamic keys, without its detach: residual targets are
        the last frame plus the prediction times the one-step difference scale."""
        torch = _torch()
        fx = self.fx
        out: Dict[str, Any] = {}
        offset = 0
        for variable, _, levels in fx.target_channel_layout:
            values = prediction[:, offset:offset + levels]
            offset += levels
            if variable not in self.schema.dynamic_keys:
                continue
            scale = fx._statistic(fx.diffs_stddev_by_level, variable)
            lf = last[variable]
            lf4 = lf[:, None] if lf.ndim == 3 else lf
            if scale is not None:
                values = values * scale.to(values.device, values.dtype)
            values = values + lf4
            if levels == 1:
                values = values[:, 0]
            if variable in self.missing:
                values = torch.where(self.missing[variable], torch.full_like(values, self.fill[variable]), values)
            out[variable] = values
        return out

    def decode_check(self, frames: Sequence[Mapping[str, Any]], valid_time_s: int) -> Dict[str, Any]:
        """This decode against the extractor's own ``postprocess_forecasts`` on one step from ``frames`` (oldest first,
        raw: missing values as NaN): the largest difference where both are finite, and whether the missing points
        agree."""
        torch = _torch()
        with torch.no_grad():
            prepared = [self.prepare(f) for f in frames]
            pred = self._predict(prepared, valid_time_s)
            raw = {k: torch.stack([torch.as_tensor(f[k], dtype=self.dtype, device=self.device) for f in frames], dim=1)
                   for k in self.schema.dynamic_keys}
            raw.update(self.static)
            stock = self.fx.postprocess_forecasts(pred, raw)
            ours = self.restore_missing(self._decode(pred, prepared[-1]))
        worst, nan_agree = 0.0, True
        for k in self.schema.dynamic_keys:
            a = ours[k].float()
            b = stock[k].float().to(a.device)
            fa, fb = torch.isfinite(a), torch.isfinite(b)
            nan_agree = nan_agree and bool(torch.equal(fa, fb))
            both = fa & fb
            if bool(both.any()):
                worst = max(worst, float((a - b)[both].abs().max()))
        return {"max_abs_difference": worst, "missing_points_agree": nan_agree,
                "against": "the extractor's postprocess_forecasts"}

    def describe(self) -> Dict[str, Any]:
        torch = _torch()
        commit = self.commit or getattr(self.model.config, "_commit_hash", None)
        noise = self.noise.detach().cpu().numpy().astype(np.float32).tobytes()
        return {
            "name": self.name, "revision": self.revision, "commit": commit, "loader": self.row["loader"],
            "model_class": self.row["model_class"], "dtype": str(self.dtype).replace("torch.", ""),
            "n_history": self.n_history, "noise": self.row.get("noise"), "noise_seed": self.noise_seed,
            "noise_sha256_16": hashlib.sha256(noise).hexdigest()[:16],
            "gradient_checkpointing": self.gradient_checkpointing, "checkpointed_modules": self.checkpoint_modules,
            "checkpoint_rows": self.checkpoint_rows,
            "offload_activations": self.offload_activations, "deterministic_algorithms": self.deterministic,
            "hub_kernels": self.hub_kernels,
            "attn_implementation": getattr(self.model.config, "_attn_implementation", None),
            "credit": self.row.get("credit"), "trained_through": self.row.get("revisions", {}).get(self.revision),
            "torch": torch.__version__,
        }


def schema_for(name: str, *, revision: Optional[str] = None, local_files_only: bool = False) -> StateSchema:
    """A table model's schema from its feature extractor alone (no weights loaded)."""
    import transformers

    row = model_row(name)
    fx = getattr(transformers, row["extractor_class"]).from_pretrained(
        row["name"], revision=revision or "main", local_files_only=bool(local_files_only))
    level, surface = dynamic_keys_from_layout(fx.input_variables, fx.target_variables, fx.static_variables,
                                              fx.forcing_variables, fx.global_variables, fx.atmospheric_variables)
    return StateSchema(level_keys=level, surface_keys=surface, static_keys=tuple(fx.static_variables),
                       levels_hpa=tuple(float(p) for p in fx.pressure_levels),
                       lat_deg=fx.latitudes.numpy().astype(np.float64), lon_deg=fx.longitudes.numpy().astype(np.float64),
                       time_step_s=int(fx.time_step_hours) * 3600)


def load_model(name: str, **kw):
    """A model from the table by name (``weathernext2-mini`` or ``weathernext-community/weathernext2-mini``, ...)."""
    row = model_row(name)
    if row["loader"] == "transformers-feature-extractor":
        return FeatureExtractorModel(row["name"], **kw)
    raise ValueError(f"unknown loader {row['loader']!r}")

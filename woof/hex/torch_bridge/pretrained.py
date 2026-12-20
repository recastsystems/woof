# SPDX-License-Identifier: Apache-2.0
"""Experimental local, portable hillclimb models. No downloads or remote code.

The bundle holds the physics configuration and small learned parameters.
A researcher supplies the weather case at execution time. Loading never
starts a forecast, changes the benchmark store or claims a device.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

import torch

from ..hillclimb import recipe as recipes
from ..hillclimb.bench_common import bench_root
from .metrics import HillclimbLoss, score_runs


def _write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def _digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def _file(folder, name):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != folder.resolve():
        raise ValueError(f"expected regular local file {name}")
    return path


@dataclass(frozen=True)
class HexConfig:
    """Physics settings independent of a machine, grid file or observation archive."""
    physics: str = "gfs_v17"
    steps: int = 1
    dt_seconds: float | None = None
    segment_steps: int | None = None
    offload: bool = False
    recipe_sha256: str | None = None
    manifest_sha256: str | None = None
    model_type = "gpuwm_hex"

    def __post_init__(self):
        if self.physics not in ("gfs_v17", "regional-moist", "regional-surface"):
            raise ValueError(f"unknown physics {self.physics}")
        for v in (self.steps, self.segment_steps if self.segment_steps is not None else 1):
            if type(v) is not int or v < 1:
                raise ValueError("steps and segment_steps must be positive integers")
        if self.dt_seconds is not None and (not math.isfinite(self.dt_seconds) or self.dt_seconds <= 0):
            raise ValueError("dt_seconds must be positive and finite")
        if type(self.offload) is not bool:
            raise ValueError("offload must be a boolean")
        if self.physics == "gfs_v17" and (self.segment_steps is not None or self.offload):
            raise ValueError("GFS uses the window's own chunk and offload plan")

    def to_dict(self):
        return dict(asdict(self), model_type=self.model_type, architectures=["HexForWeatherForecasting"],
                    format_version=1)

    def save_pretrained(self, directory):
        folder = Path(directory)
        folder.mkdir(exist_ok=True, parents=True)
        _write(folder/"config.json", self.to_dict())

    @classmethod
    def from_pretrained(cls, directory):
        doc = json.loads(_file(Path(directory), "config.json").read_text(encoding="utf-8"))
        if doc.pop("model_type", None) != cls.model_type or doc.pop("format_version", None) != 1:
            raise ValueError("expected a gpuwm_hex configuration, format version 1")
        doc.pop("architectures", None)
        return cls(**doc)


@dataclass
class HexOutput:
    prediction: dict
    loss: torch.Tensor | None = None
    surface: dict | None = None


def _artifact(directory, recipe):
    """Recheck the companion package's provenance rules at both ends of a copy."""
    from ..hillclimb import ml
    p = Path(directory)
    if p.is_symlink():
        raise ValueError("a portable assets folder cannot be a symlink")
    manifest = json.loads(_file(p,"manifest.json").read_text(encoding="utf-8"))
    name = manifest.get("weights_file")
    if name not in ("weights.npz", "weights.pt"):
        raise ValueError("expected weights.npz or weights.pt in assets")
    if _digest(_file(p, name)) != recipe.options["ml.weights"]:
        raise ValueError("weight digest differs from ml.weights")
    checked = ml.validate_artifact(p)
    if checked["architecture"] != recipe.options.get("ml.architecture", "ColumnPhysicsCorrector"):
        raise ValueError("manifest architecture differs from the recipe")
    if recipe.options.get("ml.autograd",checked["autograd"]) != checked["autograd"]:
        raise ValueError("training method differs from the recipe")
    return checked


def _network(folder, manifest):
    architecture = manifest["architecture"]
    if architecture == "ColumnPhysicsCorrector":
        from .column_tendency import load_weights
        return load_weights(folder / "weights.npz")
    from ..ad.learned_correction import load_network
    return load_network(folder / "weights.pt", architecture)


class HexForWeatherForecasting(torch.nn.Module):
    """Load a local hillclimb result, or bind native physics for a tensor forecast."""

    config_class = HexConfig

    def __init__(self, config=None, *, recipe=None, assets=None):
        super().__init__()
        self.recipe = recipes.default() if recipe is None else recipes.load(
            recipe.to_json() if isinstance(recipe, recipes.Recipe) else recipe)
        config = config or HexConfig()
        if config.recipe_sha256 is not None and config.recipe_sha256 != self.recipe.sha256:
            raise ValueError("recipe digest differs from config.json")
        self.assets = None if assets is None else Path(assets).resolve()
        self.manifest, self.correction = None, None
        manifest_hash = None
        if "ml.weights" in self.recipe.options:
            if assets is None:
                raise ValueError("the learned recipe needs a validated training artifact")
            self.manifest = _artifact(assets, self.recipe)
            manifest_hash = _digest(self.assets/"manifest.json")
            if config.manifest_sha256 and manifest_hash != config.manifest_sha256:
                raise ValueError("training manifest digest differs from config.json")
            self.correction = _network(self.assets, self.manifest)
        elif assets is not None or config.manifest_sha256 is not None:
            raise ValueError("unreferenced training artifact")
        self.config = replace(config, recipe_sha256=self.recipe.sha256, manifest_sha256=manifest_hash)
        self.layer, self.window, self.feedback = None, None, None
        self.geometry, self.background = None, None

    @classmethod
    def from_recipe(cls, recipe, *, root=None, config=None, assets=None):
        from ..hillclimb.bench import load_recipe
        r = recipe if isinstance(recipe, recipes.Recipe) else load_recipe(recipe)
        if "ml.weights" in r.options and assets is None:
            key = r.options["ml.weights"]
            if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                raise ValueError("ml.weights must be a SHA-256 digest")
            assets = bench_root(root)/"models"/key
        return cls(config, recipe=r, assets=assets)

    @classmethod
    def from_training(cls, directory, *, config=None):
        """Open a local hillclimb training result without registering it in a benchmark."""
        folder = Path(directory)
        return cls.from_recipe(_file(folder, "recipe.json"), assets=folder, config=config)

    def _check_weights(self):
        if self.assets is None:
            return
        _artifact(self.assets, self.recipe)
        if _digest(self.assets/"manifest.json") != self.config.manifest_sha256:
            raise ValueError("training manifest changed after loading")
        if self.correction is not None:
            saved = _network(self.assets, self.manifest).state_dict()
            if any(not torch.equal(x.cpu(),saved[k]) for k,x in self.correction.state_dict().items()):
                raise ValueError("weights changed since training. Export a new training manifest before bundling")

    def save_pretrained(self, directory):
        """Save a self-contained recipe and its checked weights to a new or empty directory."""
        self._check_weights()
        folder = Path(directory)
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError("choose an empty model directory")
        folder.mkdir(parents=True, exist_ok=True)
        if self.assets is not None:
            assets = folder/"assets"
            assets.mkdir()
            for name in ("manifest.json", self.manifest["weights_file"]):
                shutil.copyfile(_file(self.assets, name), assets/name)
            _artifact(assets, self.recipe)
        _write(folder/"recipe.json", self.recipe.to_json())
        self.config.save_pretrained(folder)
        (folder/"README.md").write_text(
            "---\nlibrary_name: woof hex\ntags:\n- weather-forecasting\n---\n\n"
            "# Hex weather forecast\n\nExperimental local physics configuration. "
            f"Recipe {self.recipe.recipe_id}. Load this directory with "
            "woof.hex.torch_bridge.pretrained.HexForWeatherForecasting.from_pretrained. "
            "Supply a compatible weather case and runtime separately.\n", encoding="utf-8")
        return folder

    @classmethod
    def from_pretrained(cls, directory):
        p = Path(directory)
        config = HexConfig.from_pretrained(p)
        recipe = recipes.load(_file(p,"recipe.json"))
        if not config.recipe_sha256 or ("ml.weights" in recipe.options and not config.manifest_sha256):
            raise ValueError("missing recipe or manifest digest")
        return cls(config, recipe=recipe, assets=p/"assets" if (p/"assets").exists() else None)

    def register_artifact(self, *, root=None):
        if self.assets is not None:
            from ..hillclimb.ml import register_artifact
            self._check_weights()
            return register_artifact(self.assets, root=root)

    def edit(self, changes, *, root=None, assets=None):
        """Return a new recipe, resolving replacement weights from assets or a registry.

        If the weight digest stays fixed, reuse the validated local files.
        Only options change. The caller binds the new model to its own case.
        """
        self._check_weights()
        updated = self.recipe.with_options(changes)
        cfg = replace(self.config, recipe_sha256=None, manifest_sha256=None)
        if assets is None and updated.options.get("ml.weights") == self.recipe.options.get("ml.weights"):
            assets = self.assets
        return type(self).from_recipe(updated, config=cfg, root=root, assets=assets)

    @staticmethod
    def apply_edits(edits, init_in, init_out, **kwargs):
        from ..hillclimb.edit import apply_edits
        return apply_edits(edits, init_in, init_out, **kwargs)

    @staticmethod
    def hillclimb_train(*args, **kwargs):
        from ..hillclimb.train import train
        return train(*args, **kwargs)

    @staticmethod
    def hillclimb_fast(cache, out, *, proposals=None, **kwargs):
        """Run one column trial or rank several proposals in one shared time budget."""
        from ..hillclimb import fast
        if proposals is not None:
            return fast.sweep(cache, out, proposals, **kwargs)
        return fast.run(cache, out, **kwargs)

    score = staticmethod(score_runs)

    def run_window(self, engine, model, window, **kwargs):
        """Use the recipe's reverse form on an existing live tendency engine."""
        from .autograd import run_window
        provenance = (self.manifest or {}).get("autograd")
        form = self.recipe.options.get("ml.autograd", provenance or "v1")
        if form == "trajectory":
            raise ValueError("trajectory training has no live reverse form. Bind a global window to use the fitted rates")
        if "form" in kwargs and kwargs["form"] != form:
            raise ValueError("form differs from the recipe or training manifest")
        kwargs["form"] = form
        return run_window(engine, model, window, **kwargs)

    def bind_global(self, window, *, init=None):
        if self.config.physics != "gfs_v17":
            raise ValueError("bind_global requires gfs_v17")
        if self.config.dt_seconds is not None and self.config.dt_seconds != window.dt:
            raise ValueError("configured step length differs from the native window")
        self.window = window
        self.geometry, self.background = None, None
        if init is not None:
            from .remap import Mesh
            from .regional import CoupledState
            mesh, self.background = Mesh.from_init(init)
            self.geometry = CoupledState(mesh, window.scalar_names, window.dycore.atmosphere.terrain)
        return self

    def bind_regional(self, grid, init, *, start=None, cache_mib=None):
        """Build on the current device. A cache limit selects host snapshot storage."""
        if not self.config.physics.startswith("regional") or self.config.dt_seconds is None:
            raise ValueError("bind_regional needs regional physics and dt_seconds")
        allowed = {"ml.form", "ml.state_fraction", "ml.autograd"}
        if self.manifest is not None and self.manifest["architecture"] != "ColumnPhysicsCorrector":
            allowed.update({"ml.architecture", "ml.weights", "ml.scale", "ml.duration_steps",
                            "ml.cap_theta", "ml.cap_qv", "ml.cap_u", "ml.cap_v"})
            if self.config.segment_steps not in (None, 1):
                raise ValueError("stepwise corrections require segment_steps=1")
        if set(self.recipe.options) - allowed or self.recipe.start:
            raise ValueError("global benchmark edits need the GFS window or generate(case_ids=...)")
        from ..ad.compiled.regional import RegionalMoistCompiledModel
        from .regional import RegionalLayer
        from .remap import Mesh
        cls = RegionalMoistCompiledModel
        if self.config.physics == "regional-surface":
            from ..ad.compiled.simplified_model import SimplifiedPhysicsRegionalModel
            cls = SimplifiedPhysicsRegionalModel
        if cache_mib is not None and cache_mib <= 0:
            raise ValueError("cache_mib must be positive")
        model = cls(Path(grid),Path(init),Path(start or init),dt=self.config.dt_seconds,pinned_snapshots=False,
                    host_snapshots=cache_mib is not None, max_vram_bytes=int(cache_mib or 30720)*2**20)
        try:
            mesh, self.background = Mesh.from_init(init)
            self.layer = RegionalLayer(model, mesh)
            self.geometry = self.layer
            if self.correction is not None:
                from .feedback import RegionalCorrection
                options = self.recipe.options
                caps = {k: options.get("ml.cap_" + k, c) for k, c in self.manifest["caps"].items()}
                self.feedback = RegionalCorrection(
                    self.layer, init, self.correction.to(mesh.lat.device),
                    scale=options.get("ml.scale", 1.), caps=caps,
                    duration_steps=options.get("ml.duration_steps", 0))
        except BaseException:
            model.close()
            self.layer = self.geometry = self.feedback = self.background = None
            raise
        return self

    def map_frame(self, mapping, frame, *, member=0, fraction=None, recompute=False):
        """Insert a physical AI frame into this case, retaining unpredicted fields."""
        if self.geometry is None or mapping.mesh is not self.geometry.mesh:
            raise ValueError("construct StateMap on model.geometry.mesh after binding the case and init")
        if fraction is None:
            fraction = self.recipe.options.get("ml.state_fraction",1.)
        physical = mapping.to_hex(frame, self.background, member=member, fraction=fraction, recompute=recompute)
        base = None
        if self.window is not None:
            base = {"scalars":torch.as_tensor(self.window.x0["scalars"],device=mapping.mesh.lat.device)}
        return self.geometry.couple(physical,base=base)

    def weather_step(self, mapping, frame, *, channels=None, parent=None, member=0,
                     fraction=None, driving=(), recompute=False, **kwargs):
        """Map one AI frame through Hex and back. Preserve the supplied channel order.

        Pass a physical dictionary or one packed frame and its Channels. The
        caller supplies the parent forecast outside a regional domain. The
        returned dictionary includes only the requested fields.
        """
        if channels is not None and channels.grid is not mapping.grid:
            raise ValueError("use the same grid object for the channel order and state map")
        def unpack(x):
            return channels.unpack(x) if channels is not None else x

        if channels is not None and channels.carry and parent is None:
            raise ValueError("carried channels require a parent forecast at the output time")
        source = unpack(frame)
        fallback = None if parent is None else unpack(parent)
        if fallback is not None:
            mapping.grid.validate(fallback)
            if next(iter(fallback.values())).shape[0] != next(iter(source.values())).shape[0]:
                raise ValueError("parent and source must have the same number of members")
        x = self.map_frame(mapping, source, member=member, fraction=fraction, recompute=recompute)
        if driving:
            if self.layer is None:
                raise ValueError("lateral frames require a regional model")
            kwargs["boundaries"] = [
                (t,self.map_frame(mapping, unpack(f), member=member, fraction=fraction, recompute=recompute))
                for t,f in driving
            ]
        result = self(x,**kwargs)
        physical = self.geometry.physical(result.prediction)
        outside = None if fallback is None else {k:v[member:member+1] for k,v in fallback.items()}
        mapped = mapping.from_hex(physical,parent=outside)
        # The atmospheric step does not evolve prescribed ocean temperatures.
        from .weather import SST
        if SST in source and SST not in mapped:
            mapped[SST] = (outside[SST] if outside is not None and SST in outside
                           else source[SST][member:member+1])
        missing = set(source) - set(mapped)
        if missing:
            raise ValueError(f"the selected physics cannot diagnose {sorted(missing)}")
        output = {k:mapped[k] for k in source}
        if channels is None:
            return output
        return channels.pack(output, parent=None if parent is None else parent[member:member+1])

    def column_rates(self, features, levels, steps):
        """Apply the manifest caps and duration, preserving gradients to the column weights."""
        from .column_features import THETA_CAP, QV_CAP
        if self.correction is None or self.manifest["architecture"] != "ColumnPhysicsCorrector":
            raise ValueError("no initial column checkpoint in this recipe")
        if features.ndim != 2:
            raise ValueError("one global window takes [cell,31] features. For batches use fast_columns.batched_rates")
        opts = self.recipe.options
        duration = opts.get("ml.duration_steps",0)
        rates = {}
        for k, raw, default in zip(("theta","qv"), self.correction(features), (THETA_CAP,QV_CAP)):
            if levels < len(raw):
                raise ValueError("column correction has more levels than the mesh")
            cap = opts.get("ml.cap_"+k, self.manifest["caps"][k])
            rate = cap * (opts.get("ml.scale",1.) * raw / default).clamp(-1.,1.)
            rate = torch.nn.functional.pad(rate, (0,0,0,levels-len(raw)))
            if 0 < duration < steps:
                rate = rate[None] * (torch.arange(steps,device=rate.device) < duration)[:,None,None]
            rates[k] = rate.contiguous()
        return rates

    def _global(self, state, steps, features, kwargs):
        from .global_window import run_global
        if self.window is None:
            raise ValueError("bind a built gfs_v17 window before tensor evaluation")
        options = self.recipe.options
        supported = {"ml.architecture","ml.weights","ml.scale","ml.form","ml.autograd","ml.duration_steps",
                     "ml.cap_theta","ml.cap_qv","ml.state_fraction"}
        unknown = [k for k in options if not k.startswith("mult.") and k not in supported]
        if self.recipe.start or unknown or options.get("ml.form","column") not in ("column","ai-start","hybrid"):
            raise ValueError(f"use generate(case_ids=...) for start or non-column edits {unknown}")
        multipliers = {k[5:]:v for k,v in options.items() if k.startswith("mult.")}
        # Runtime tensors are trial values. Only an explicit edit changes the saved recipe.
        multipliers.update(kwargs.pop("multipliers", {}))
        if self.manifest is not None:
            if self.manifest["architecture"] != "ColumnPhysicsCorrector":
                raise ValueError("use a regional stepwise correction or generate(case_ids=...) for this architecture")
            if features is None or "rates" in kwargs:
                raise ValueError("supply fixed initial column features, without a second rate table")
            if "rate_steps" in kwargs:
                raise ValueError("edit ml.duration_steps to change the saved correction interval")
            # Keep one rate field and apply the time mask in the native step.
            # At 60 km a 1200-step pair of dense rate tables exceeds 80 GiB.
            kwargs["rate_steps"] = options.get("ml.duration_steps",0)
            kwargs["rates"] = self.column_rates(features, self.window.x0["rho"].shape[0], 1)
        return run_global(self.window, steps, initial=state, multipliers=multipliers, **kwargs)

    def forward(self, state=None, *, steps=None, features=None, labels=None, loss_fn=None, **kwargs):
        """A tensor forecast. loss_fn(prediction, labels) may include any differentiable observation operator."""
        n = self.config.steps if steps is None else steps
        surface = None
        form = self.recipe.options.get("ml.form")
        if form in ("ai-start", "hybrid") and state is None:
            raise ValueError("this recipe needs a mapped initial state from map_frame")
        if form == "ai-boundary" and not kwargs.get("boundaries"):
            raise ValueError("this recipe needs mapped boundary frames")
        if self.config.physics == "gfs_v17":
            prediction = self._global(state, n, features, kwargs)
        else:
            if self.layer is None:
                raise ValueError("bind a regional case before forecasting")
            kwargs.setdefault("segment_steps",self.config.segment_steps)
            kwargs.setdefault("offload",self.config.offload)
            if features is not None:
                raise ValueError("fixed initial column features need the GFS window")
            if self.feedback is not None:
                if "update" in kwargs or kwargs["segment_steps"] not in (None, 1):
                    raise ValueError("the stepwise model supplies its own update every step")
                kwargs.update(update=self.feedback, segment_steps=1)
            prediction = self.layer(self.layer.initial() if state is None else state, n, **kwargs)
            if self.config.physics == "regional-surface":
                surface = self.layer.surface(prediction)
        if loss_fn is not None:
            loss = loss_fn(prediction,labels)
        elif labels is not None:
            if not labels:
                raise ValueError("labels must name at least one prognostic")
            for k, v in labels.items():
                if k not in prediction or prediction[k].shape != v.shape:
                    raise ValueError(f"label {k} must match a forecast field without broadcasting")
            loss = sum(torch.nn.functional.mse_loss(prediction[k],v) for k,v in labels.items()) / len(labels)
        else:
            loss = None
        return HexOutput(prediction, loss, surface)

    @torch.no_grad()
    def generate(self, state=None, *, case_ids=None, out_dir=None, root=None, **kwargs):
        """Return forecast tensors, or execute the saved recipe on development cases."""
        if case_ids is None:
            if root is not None or out_dir is not None:
                raise ValueError("out_dir and root need case_ids")
            return self(state,**kwargs).prediction
        if state is not None or out_dir is None or kwargs:
            raise ValueError("case execution takes case_ids, out_dir and optional root only")
        from ..hillclimb.bench import run_cases
        self.register_artifact(root=root)
        return run_cases(self.recipe,case_ids,out_dir,root=root)

    def close(self):
        if self.layer is not None:
            self.layer.close()
            self.layer = None
        self.geometry, self.background, self.window, self.feedback = None, None, None, None

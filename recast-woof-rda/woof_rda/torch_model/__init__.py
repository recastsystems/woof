"""WOOF-RDA 4D-Var with any PyTorch forecast model (experimental, opt-in).

Needs the ``torch`` extra (``pip install "recast-woof-rda[torch]"``); nothing else in WOOF-RDA imports this package.

Python API::

    from woof_rda.torch_model import load_model, run_torch_4dvar, CallableModel, StateSchema

    model = load_model("weathernext2-mini", revision="<2023", device="cuda")
    receipt = run_torch_4dvar(model, static=static, history=[frame_m6], background_from=[frame_m12, frame_m6],
                              start="2023-03-31T09:00:00Z", window_hours=6, obs_dir=obs, out_dir=out)

Any other model: ``CallableModel(fn, schema, n_history=1, static=..., history=...)`` with ``fn(frames, valid_time_s)``
returning the next state as torch tensors (see ``models.py``).
"""
from .schema import INCREMENTS, ROLES, StateSchema, load_model_table, model_row, regular_grid

__all__ = ["INCREMENTS", "ROLES", "StateSchema", "load_model_table", "model_row", "regular_grid",
           "CallableModel", "FeatureExtractorModel", "load_model", "schema_for", "run_torch_4dvar"]


def __getattr__(name):
    if name in ("CallableModel", "FeatureExtractorModel", "load_model", "schema_for"):
        from . import models

        return getattr(models, name)
    if name == "run_torch_4dvar":
        from .fourdvar import run_torch_4dvar

        return run_torch_4dvar
    raise AttributeError(name)

# SPDX-License-Identifier: Apache-2.0
"""The engine adapters that ship with woof (see :mod:`woof.ad.torch.registry`)."""
from __future__ import annotations

from woof.ad.torch.registry import EngineAdapter

__all__ = ["arwen_regional"]


def arwen_regional() -> EngineAdapter:
    """The regional engine through its native adjoint (``woof.ad.regional``).

    The suite it supports, and what it refuses, is the regional adjoint's
    (docs/adjoint.md): a configuration outside it is refused by name when the
    model is made, not at the first backward pass.
    """
    from woof.ad.regional import cases, session, suite

    def check(state, cfg):
        suite.check_config(cfg)
        suite.check_state(state)

    def put_field(state, name, values):
        dst = session.get_field(state, name)
        if tuple(values.shape) != tuple(dst.shape):
            raise ValueError(f"{name}: shape {tuple(values.shape)} given, the engine holds {tuple(dst.shape)}")
        # in place: the engine's buffer (and every view of it) stays the one the engine made
        dst[...] = values.astype(dst.dtype, copy=False)

    def advance(state, cfg, steps):
        from woof.core import dycore
        for _ in range(int(steps)):
            dycore.step(state, cfg)
        return state

    def gradient(state, cfg, steps, seeds, slots=None):
        return session.Adjoint(state, cfg).gradient(int(steps), seeds, slots=slots)

    def adjoint_precision() -> str:
        """The arithmetic a gradient takes here with no choice given; double on a host that has no card to ask."""
        try:
            return {"f32": "float32", "f64": "float64"}[session.gradient_precision()]
        except ValueError:
            raise                                               # a WOOF_AD_GRAD_PREC that is not one of the choices
        except Exception:                                       # noqa: BLE001 -- no card, no driver
            return "float64"

    def build_case(name):
        session.attach()
        return cases.build_case(name)

    fields = tuple(session.PROGNOSTIC)
    return EngineAdapter(
        name="arwen-regional", fields=fields, prepare=session.attach, check=check,
        copy_state=cases.snapshot, get_field=session.get_field, put_field=put_field, advance=advance,
        gradient=gradient, build_case=build_case, cases=tuple(cases.CASES), precision="float32",
        adjoint_precision=adjoint_precision(),
        note="WOOF-ArWen regional engine, one physics suite (docs/adjoint.md); float32 forward, float32 adjoint on a card "
             "slow in double and float64 on any other")

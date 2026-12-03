# SPDX-License-Identifier: Apache-2.0
"""The adjoint doors' back ends.

``plan`` (the default) is the recorded-plan route every door has run since 0.5: the CUPTI recording of the production
forward, sealed into a plan and replayed by ``ad-binder`` with its derivative images.  Nothing here changes it.

``livetape`` (experimental, off unless asked for by name) carries the tangent-linear and adjoint of the SA-TKE-EDMF
boundary layer of the ``tempo_edmf`` suite (:mod:`woof.hex.ad.livetape`): kernels generated from the engine's own column
source by operator overloading, compiled through NVRTC, and checked on the arguments a real forecast passed, captured
through the engine's launch observer (``woof.core.launch_observer``, gpuwm 3.0.7).  It answers ``adjoint-test`` with
kernel-level checks (``--livetape-capture FILE`` or ``--livetape-plan RUN/global-plan.json``).  A whole-step tape is
not offered, so ``tangent`` and ``sensitivity`` refuse it in one line naming what is missing.  It never changes the
forecast: the forward it observes is the forecast door's own, and with nothing attached the observer slot is empty.

THE BREAKAGE THE REFUSALS PREVENT: without them the back end would fail deep in a run (no observer means no launch is
seen and the capture is empty; a derivative generated from one engine column source and run against another forward
would be a wrong derivative that still passes its own dot test).
"""
from __future__ import annotations

import importlib.util
from importlib import resources

BACKENDS = ("plan", "livetape")
DEFAULT_BACKEND = "plan"
EXPERIMENTAL = frozenset({"livetape"})
#: the doors a second back end may be asked for on (param-grad stays on the plan route)
BACKEND_DOORS = ("tangent", "adjoint-test", "sensitivity")
#: the doors the live tape answers (kernel-level checks); the others refuse it by name
LIVETAPE_DOORS = ("adjoint-test",)
#: the forecast suite whose kernels the live tape differentiates
LIVETAPE_SUITE = "tempo_edmf"
LIVETAPE_PACKAGE = "livetape"


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _has_kernels() -> bool:
    try:
        return resources.files("woof.hex.ad").joinpath(LIVETAPE_PACKAGE, "MANIFEST.json").is_file()
    except (ModuleNotFoundError, FileNotFoundError):
        return False


def livetape_blockers() -> list[str]:
    """What stops the live-tape back end on this install, one short clause each (empty: it can run)."""
    out = []
    if not _has_module("woof.core.launch_observer") or not _has_module("woof.ad"):
        out.append("the installed woof has no launch observer and no woof.ad (recast-woof 1.2.0 or later carries both)")
    if not _has_kernels():
        out.append(f"this wheel ships no live-tape kernels (woof/hex/ad/{LIVETAPE_PACKAGE}/MANIFEST.json)")
    return out


def refusal(backend: str, door: str, table: dict | None = None) -> str | None:
    """The one-line refusal for ``--ad-backend backend`` on ``door``, or None when it may run."""
    if backend == DEFAULT_BACKEND:
        return None
    if backend not in BACKENDS:
        return f"--ad-backend {backend}: the back ends are {', '.join(BACKENDS)}"
    if door not in BACKEND_DOORS:
        return f"--ad-backend {backend} runs on {', '.join(BACKEND_DOORS)}, not on {door}"
    if door not in LIVETAPE_DOORS:
        from .livetape.door import WHOLE_STEP_REFUSAL
        return f"--ad-backend {backend} (experimental) answers {', '.join(LIVETAPE_DOORS)} only: {WHOLE_STEP_REFUSAL}"
    blockers = livetape_blockers()
    if blockers:
        return f"--ad-backend {backend} (experimental) cannot run here: " + "; ".join(blockers)
    return None

# SPDX-License-Identifier: Apache-2.0
"""The live-tape adjoint back end (experimental, off by default): ``--ad-backend livetape``.

Tangent-linear and adjoint kernels of the SA-TKE-EDMF boundary layer of the ``tempo_edmf`` suite, made by operator
overloading from the engine's own column source (:mod:`.generate`), compiled through NVRTC (:mod:`.kernels`), checked
on kernel launches captured from a real forecast through the engine's launch observer (:mod:`.capture`, :mod:`.door`).
It never changes a forecast and nothing imports it unless asked for by name.  A whole-step tape is refused by name
(:data:`.door.WHOLE_STEP_REFUSAL`).
"""

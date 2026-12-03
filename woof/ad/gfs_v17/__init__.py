# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of the gfs_v17 physics step (experimental, opt-in, off by default).

The forward is :mod:`woof.core.gfs_group` bound by :mod:`woof.core.gfs_v17_bind`: one pool of CCPP-named device
arrays that every slot reads and writes in the suite definition file's order, with the surface loop twice.  The
derivative follows the same pool:

* :mod:`.pool` - the derivative pool: the same standard names (slice names such as ``specific_humidity`` are views of
  their base array, as in the forward), binary64, created as zeros on first use.
* :mod:`.step` - :class:`~.step.GfsV17StepTwin`: the recorded-trajectory design.  ``record`` runs the real forward
  slot by slot and stores, before each slot, the inputs that slot's twin reads; ``tl`` and ``ad`` replay the slots
  forward and in reverse from those records.  A slot whose twin does not exist is REFUSED BY NAME before anything
  runs (never skipped, never identity); :func:`~.step.coverage` says which slots have a twin and why each
  other slot has none.
* :mod:`.generated` - the exact twins of the driver's bookkeeping slots (get_prs_fv3, get_phi_fv3,
  GFS_suite_interstitial_1..4, GFS_PBL/GWD generic pre/post, GFS_photochemistry_post) and of the hand-over,
  generated from the bound forward's own cupy code by :mod:`.gen_bookkeeping`, pinned to it by source digest
  (:mod:`.pins`).
* :mod:`.check` - the gates on real columns: tangent-linear against centred finite differences of the forward, per
  input and output, with switch columns named; the dot test; both in binary64.

Nothing here is imported by a forecast.  With it absent or present, every forward is the same bytes.
"""
from .step import (GfsV17TwinMissing, GfsV17StepTwin, coverage, registered_twins, step_schedule)  # noqa: F401

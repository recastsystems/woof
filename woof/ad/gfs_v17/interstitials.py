# SPDX-License-Identifier: Apache-2.0
"""The base class of every gfs_v17 slot twin (the declarations the step, the coverage and the gates read).

The bookkeeping slots' tangent-linear and adjoint (get_prs_fv3, get_phi_fv3, GFS_suite_interstitial_1..4, the PBL
and GWD generic pre/post, GFS_photochemistry_post) are GENERATED from the bound forward's own source by
:mod:`woof.ad.gfs_v17.gen_bookkeeping` into :mod:`woof.ad.gfs_v17.generated.interstitials_gen`; no hand-written
twin of them ships.
"""
from __future__ import annotations


class SlotTwin:
    slot: str = ""
    forward: tuple = ()          # GfsV17Bindings methods (and module functions) whose source is pinned
    reads: tuple = ()
    inputs: tuple = ()
    outputs: tuple = ()
    switches: str = ""           # what the linearisation holds, for the receipt
    # The declared held list (woof.ad.gates G3: a zero derivative passes only on a declared held direction).
    # held_inputs: real inputs the forward reads only through discrete decisions (a level index from a comparison),
    # so their exact derivative is zero everywhere off the switch.  discrete_outputs: outputs whose every value is
    # an integer (a level index carried in a real array), so their derivative is zero wherever it exists.  The gates
    # (check.slot_gates) prove each declaration on the real columns: the tangent is exactly zero, and the forward
    # moves only in columns that cross a switch, which are counted.
    held_inputs: tuple = ()
    discrete_outputs: tuple = ()

    def tl(self, f, d):
        raise NotImplementedError

    def ad(self, f, a):
        raise NotImplementedError

    def outputs_for(self, f):
        return self.outputs

    def inputs_for(self, f):
        return self.inputs

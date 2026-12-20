# SPDX-License-Identifier: Apache-2.0
"""``woof hex hillclimb``: a benchmark an AI agent climbs, on the ``gfs_v17`` 60 km global track.

EXPERIMENTAL, off by default: nothing here runs unless a ``hillclimb`` word is typed, and no forecast changes
because this package exists.

An agent proposes a recipe (option values on top of the track's default), runs it on frozen cases, reads the
scorer's numbers and, where the engine has a derivative, the gradient of the score's bias term with respect to the
differentiable multipliers; it repeats until its budget or the stop rule ends the climb, then submits one recipe
to the held-out test set.

The words, one module each (``door.WORDS``):

* ``options``, ``schema``      the option catalogue and the recipe JSON Schema, generated from the engine's own
                               option tables (:mod:`.options`)
* ``validate``, ``hash``       the recipe format (:mod:`.recipe`)
* ``propose``, ``run``, ``score``, ``grad``, ``status``
                               the climb (:mod:`.climb`)
* ``tools``, ``mcp``           the agent tool manifest and its stdio server (:mod:`.tools`)
* ``bench``, ``verify``        frozen cases, the scorer, receipts and their check (:mod:`.bench`)
* ``edit``                     state edits to a case's start, the "best start" track (:mod:`.edit`)
"""

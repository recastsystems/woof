# SPDX-License-Identifier: Apache-2.0
"""The derivative doors on the gfs_v17 suite: tangent, adjoint-test, sensitivity and param-grad.

``woof hex <door> --suite gfs_v17 --mesh MESH --init INIT ...`` runs the coupled gfs_v17 step
(:mod:`woof.hex.ad.gfs_v17_coupled`: MPAS dynamics with the GFS v17 physics group's generated tangent-linear and
adjoint, :mod:`woof.ad.gfs_v17`) over a window of several steps (:mod:`woof.hex.ad.gfs_v17_window`: checkpointed,
the physics in column chunks), from the user's own start.  The suite is chosen as the forecast chooses it, by name.

Every door ends with its built-in check, printed PASS, AGREES TO FIRST ORDER, FAIL or NOT JUDGEABLE (and, for
sensitivity, RIGHT DERIVATIVE, THE FORWARD BENDS: gfs_v17_verdict.RIGHT) and kept in
``receipt.json``
(:mod:`woof.hex.ad.gfs_v17_verdict`): the derivative is compared with the window's own forward run again from
x0 + h d and x0 - h d on a centred ladder judged by the engine's house Taylor test (woof.ad.gates.taylor_test: a
PASS needs the remainder falling at second order over two decades above the state's noise floor), the tangent and
the adjoint are compared with each other (the dot test, in single-precision roundings), and a zero direction must
give zero. AGREES TO FIRST ORDER (the centred difference is steady and inside the bar of the derivative over a
decade or more, with no second-order range above the noise floor) is offered with that stated agreement and exits 0;
with --proof a result is offered only on PASS. NOT JUDGEABLE (the ladder cannot tell a right derivative from a wrong
one) is not offered: the files are kept as NAME.NOT-JUDGEABLE.ext and the door exits 4; FAIL exits 3. Each field of
sensitivity carries its own verdict: one that could not be judged is written apart and withholds no other.

THE BREAKAGE THIS PREVENTS: the four doors refused gfs_v17 (the row with backend gfs_v17_coupled existed and no
door ran it), so a user with a gfs_v17 forecast had no gradient, sensitivity or check of it from any front door.
"""
from __future__ import annotations

from contextlib import contextmanager
import argparse
import hashlib
import inspect
import json
import math
import os
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from . import gfs_v17_branches as BR
from . import gfs_v17_bends as BE
from . import gfs_v17_verdict as V

SUITE = "gfs_v17"
#: the doors --branch-judge reaches (experimental, off by default): the adjoint-test's gradient ladder and param-grad's
#: multipliers, alone and together
BRANCH_JUDGE_DOORS = ("adjoint-test", "param-grad")
DOORS = ("tangent", "adjoint-test", "sensitivity", "param-grad")

#: Window steps when --steps is not given (each door's default): a short window, as the plan route's rows have.
DEFAULT_STEPS = {"tangent": 2, "adjoint-test": 2, "sensitivity": 4, "param-grad": 4}

#: The metrics this door offers, from the window-end state: name -> (what, units).
METRICS = {
    "theta_m": ("mean modified potential temperature", "K"),
    "theta": ("mean potential temperature", "K"),
    "qv": ("mean water vapour mixing ratio", "kg kg-1"),
    "ps": ("mean column-mass surface pressure (the weight of the dry air and water between the ground and the model "
           "top per unit area: the surface pressure less the pressure at the model top)", "Pa"),
}

#: Metrics of the whole column: --levels is not a word of theirs.
COLUMN_METRICS = frozenset({"ps"})
#: The scalars that are water mass (their mixing ratios add to the column's weight in ps); number concentrations,
#: ozone and turbulence energy are not.
WATER_MASS = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")
GRAVITY = 9.80616   # MPAS's gravity (m s-2)

#: The parameters of param-grad on gfs_v17: one multiplier on each tendency the physics hands the dynamics (1 at
#: the forecast). dJ/d(alpha_f) = sum over the window's steps of the adjoint of that tendency times the tendency.
PARAMS = ("theta", "u", "v", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")

#: Card memory of the window (MiB), from the door's own runs (MEASURED_FROM), read as this process's memory:
#:   fixed_mib               the suite's tables on the card whatever the mesh (TEMPO's, RRTMGP's, the aerosol
#:                           climatology): 9,414 MiB in use between the window's stages at 120 km and at 60 km
#:   physics_mib_per_column  one column chunk of the binary64 physics with its twins' tapes (the tangent's peak at
#:                           120 km, 19,564 MiB, is this term)
#:   tape / offload          the dynamics per (cells + edges) x levels: its reverse with the step's tape on the
#:                           card (25,039 MiB in use after the taped forward at 120 km; 76,418 MiB at 60 km), or
#:                           with the step kept on the host and in files. Kept on the host, the reverse still makes
#:                           one work area of the taped rules on the card, 20 bytes x 1,296 a mesh edge (12.7 GB at
#:                           60 km) beside 20.5 GB in use: 33.2 GB at 60 km, which a 32 GB card does not hold (the
#:                           run stopped there, 1 December 2026), so the price refuses that card at 60 km
#:   tangent                 the dynamics' tangent-linear run per (cells + edges) x levels: it keeps a tangent for
#:                           every array of the step on the card and has no host offload (32,610 MiB at 60 km on a
#:                           96 GB card); only the doors that run a tangent (tangent, adjoint-test) pay it
#:   kept_physics_mib_per_column   what one column chunk's physics reverse still holds on the card when the dynamics'
#:                           reverse of the step before it starts, after the window gave back what it could: 5,491 MiB
#:                           for 2,048 columns (10,379 MiB in use there against 4,888 before any physics reverse), of
#:                           it 5,000 the SAMF twin's tape (80,000 nodes a column, 24 bytes and one adjoint word each).
#:                           Read from a census of the card's arrays, 120 km, 2 steps, GFS 2026-12-15 00Z from hour 69,
#:                           19 December 2026.  A window of one step has none; every longer one has it.  A card under
#:                           60 GB gives that tape back after each chunk now (gfs_v17_window._drop_convection_tape);
#:                           the price keeps the term until the tape on such a card has been run again at 120 km
#: MEASURED with one large tape at a time, host offload, the dynamics in parts (19 December 2026; CuPy's pool and what
#: is outside it): the physics' reverse 14,376 + 4,395 MiB at 120 km in chunks of 2,048 columns, 8,156 + 1,928 and
#: 5,717 + 1,925 MiB at 240 km in chunks of 1,024 and 512; the most in any phase 22,513 MiB, at 120 km on a 32 GB card
#: held to 24,100 MiB, where the same window had run out before.  The card itself read 23,200 MiB at most: the dynamics'
#: parts take what room there is, and CuPy keeps blocks it has freed.
#: THE BREAKAGE THE LAST ONE PREVENTS (sensitivity, 120 km x1.40962, 15 steps, the tape on a 32 GB card, 19 December
#: 2026): priced 30,556 MiB of 32,149 free without it, the reverse ran out of card memory after 12 minutes (54,067,200
#: bytes asked with 28,243,720,704 held in the pool); at 2 steps it ran and read 30,896 MiB, also over the price.
MEMORY = {"fixed_mib": 9500.0, "physics_mib_per_column": 4.9, "kept_physics_mib_per_column": 5491.0 / 2048,
          "tape_mib_per_cell_level": 0.00205,
          "offload_mib_per_cell_level": 0.00064, "tangent_mib_per_cell_level": 0.00064, "margin": 1.05}
#: Host memory (MiB), counted as the kernel counts it when it ends a process for memory: anonymous memory and shared
#: memory together. CUDA's pinned host buffers (cupyx.empty_pinned: the dynamics' reverse tape past its card share)
#: are shared memory to the kernel, so a price of anonymous memory alone misses them. The window peaks in the reverse,
#: with its pinned tape, or in the check's comparison forwards after it, once the reverse has given the tape back
#: (gfs_v17_window._gives_back_pinned_tape); host_peak_of takes the larger, never the sum.
#:   fixed_mib, mib_per_cell, mib_per_cell_step   anonymous, through the reverse: the process (with the 3,195 MiB
#:                               more a first run holds while it compiles its reverse kernels: 7,189 MiB at 240 km,
#:                               2 steps, against 3,994 warm), what the reverse keeps on the host a mesh cell, and one
#:                               checkpoint a cell for each of steps + 1
#:   states_mib_per_cell         anonymous, adjoint-test only: the states its whole-state transpose holds (5,398 MiB
#:                               over param-grad at 120 km, 1,466 at 240 km)
#:   pinned_fixed_mib, pinned_mib_per_cell   shared: CUDA's pinned host buffers beside the tape (3,404 MiB at 240 km,
#:                               4,700 at 60 km); the tangent door, which runs no reverse, holds them to the end
#:   pinned_after_mib_per_cell   shared: what stays pinned once a reverse has given its tape back
#:   tape_mib_per_cell_level     shared, in a reverse: the dynamics' tape of one step per (cells + edges) x levels;
#:                               the part past its card share (tape_card_share_mib: TAPE_SHARE of the card's free
#:                               memory, at least TAPE_CARD_MIN_MIB) is pinned host memory (60 km: 20,276 MiB past a
#:                               14,596 MiB share)
#:   offload_mib_per_cell_level  anonymous, in a reverse with host offload (the step's tape not on the card)
#:   check_mib_per_cell          anonymous: what the check's comparison forwards hold over the reverse's process
#:   held_mib_per_cell_step      anonymous, sensitivity and param-grad: what their binary64 forwards hold still, a cell and a step: the
#:                               microphysics' switches (79 MiB at 240 km, 2 steps: 0.0039) and the radiation's cloud
#:                               sub-columns, 440 words a cell each time radiation runs (0.0017, priced at every step).
#:                               Little at 2 steps; at 120 km and 15 steps it is over 3 GB and the check is the peak
#:   margin                      on the peak: the measured peaks are 0.5 s readings
#: MEASURED: gfs_v17 windows from GFS 2026-12-16 12Z, 55 levels, on a 32 GB card (240 km x1.10242 and 120 km
#: x1.40962, all four doors, 1 and 2 steps, chunks of 2,048 and 1,024, tape on the card and host offload), and 60 km
#: x1.163842 param-grad, 1 step, on a 96 GB card (GFS 2025-01-06 00Z, 18 Dec 2026): 57,603 MiB in the reverse (anon
#: 32,627 + shared 24,976), 43,015 in the check's forwards. Read from /proc/PID/status (RssAnon + RssShmem) of the
#: door's process every 0.5 to 1 s. tests/test_ad_gfs_v17_host_price.py holds the price to every point, and to the
#: 60 km 2-step kill below as a lower bound.
#: THE BREAKAGE THIS PREVENTS (a benchmark run, 18 Dec 2026, a 96 GB card on a host of 63,760 MiB): param-grad,
#: 60 km x1.163842, 2 steps, chunks of 2,048 columns, the tape's card share 14,596 MiB (free 97,312 MiB): the old
#: table (15,600 MiB + 0.0555 MiB a cell-step, anonymous memory only) priced 42,880 MiB and the door admitted it; the
#: kernel ended it in the dynamics' reverse holding anon-rss 36,145,640 kB and shmem-rss 26,033,760 kB (60,722 MiB).
#: Now 71,317 MiB, over that host.
HOST = {"fixed_mib": 4633.0, "mib_per_cell": 0.0794, "mib_per_cell_step": 0.0555, "states_mib_per_cell": 0.143,
        "pinned_fixed_mib": 3318.0, "pinned_mib_per_cell": 0.00844, "pinned_after_mib_per_cell": 0.0165,
        "tape_mib_per_cell_level": 0.000968, "offload_mib_per_cell_level": 0.000182, "check_mib_per_cell": 0.071,
        "held_mib_per_cell_step": 0.0056, "margin": 1.02}
#: the least card share of the dynamics' reverse tape (MiB): the door's own floor under TAPE_SHARE of free memory
TAPE_CARD_MIN_MIB = 2048
#: The Noah-MP land surface's adjoint, which only a reverse runs (adjoint-test, sensitivity, param-grad), on top of the
#: physics term above, measured from the tangent, which runs none.  woof's twin (woof.ad.gfsv17.noahmp
#: NoahmpGFSTwin.adjoint with its defaults) sweeps a physics chunk ``sweep_columns`` columns at a time, one thread a
#: column in blocks of ``block``; each thread keeps a tape of ``tape_nodes`` nodes of ``node_bytes`` (binary64) and one
#: adjoint word of ``word_bytes`` a node: 1,024 MiB for a sweep of 1,024 columns.  Beside the tape, its arrays: the
#: ``column_words`` real words a column of noahmpdrv_run's arguments (151 single values; 4 soil layers in smc, stc, slc
#: and smoiseq; 3 snow layers in tsnoxy, snicexy and snliqxy; 7 snow and soil layers in zsnsoxy; 2 bands in each snow
#: albedo), binary64, held ``chunk_copies`` times over the chunk (the slot's values and seeds, the twin's values,
#: outputs and gradients) and ``sweep_copies`` times over a sweep (its column copies and seeds, and the kernel's value,
#: output, seed and gradient arrays).  tests/test_ad_gfs_v17_paramgrad_price.py checks these against woof's own.
#: Measured: CuPy's pool in use rose by 1,038 MiB at each launch of the Noah-MP adjoint over a 2,048-column chunk
#: (this rule: 1,047).
NOAHMP_AD = {"sweep_columns": 1024, "block": 64, "tape_nodes": 32_768, "node_bytes": 24, "word_bytes": 8,
             "column_words": 187, "chunk_copies": 5, "sweep_copies": 6}
#: The derivative kernels' larger thread stacks, outside CuPy's pool.  CUDA keeps each thread's stack (the largest
#: frame any kernel launched so far needs, never shrunk) for every thread the card can hold resident: its SMs times
#: the most threads an SM keeps.  Read with cudaLimitStackSize at each derivative launch and allocation (gpuwm 3.0.16,
#: compute capability 12.0): the price above holds the window up to ``base_bytes`` (param-grad's first adjoint launch,
#: where the measured hold was the price); a reverse goes to ``reverse_bytes`` (the Noah-MP adjoint's 15,344 come
#: first) and a tangent to ``tangent_bytes`` (the Noah-MP tangent's 15,104, then a tangent kernel's 18,448).  So
#: param-grad and sensitivity add (16,320 - 11,792) bytes for each resident thread, 1,128 MiB on the 32 GB card they
#: were measured on (888 MiB at the first Noah-MP adjoint and 256 MiB more before the second chunk, outside the pool),
#: and tangent and adjoint-test (18,448 - 11,792) bytes, 1,657 MiB there; kept from then to the end of the window.
#: ``fallback_threads`` is that card's count, used only when the card's own cannot be read.  The door keeps the card's
#: count in memory: its receipt records the term in MiB only, as a receipt can reach a customer, who is not told which
#: card ran the job.
THREAD_STACK = {"base_bytes": 11_792, "reverse_bytes": 16_320, "tangent_bytes": 18_448, "fallback_threads": 261_120}
#: THE BREAKAGE THESE TWO PREVENT (published 0.7.8 with gpuwm 3.0.16, param-grad, 240 km x1.10242, 55 levels, 1 step,
#: chunks of 2,048 columns): priced 20,512 MiB without them; held to 20,571 MiB free, the door admitted the run and its
#: reverse ran out of card memory in the Noah-MP adjoint; held to 23,515 MiB free it ran (peak read 21,670 MiB).  On
#: the free card, its pool in use plus all the card held outside the pool reached 22,212 MiB, at a Noah-MP adjoint's
#: launch in the second chunk; priced with both, 22,796 MiB, and held to that it ran.
#: What the reverse of one operation of a dynamics step reads at most (MiB per (cells + edges) x levels): the smallest
#: part a step is cut into. Measured at 120 and 240 km, 55 levels, 19 Dec 2026, rounded up.
PART_MIB_PER_CELL_LEVEL = 0.00013
#: Disk the host offload writes under OUT/spill for one step (MiB per (cells + edges) x levels); removed after each.
#: Measured with the reverse rules' recorded arguments restored from host copies (every array argument of a
#: recorded launch is kept): 23,881 MiB at the peak of one step, x1.40962 (120 km), 55 levels, default path, 2-step
#: window, physics chunks of 1,024 columns (3 Dec 2026), 0.00265 a cell-level; 0.0028 with a 5% margin. THE
#: BREAKAGE THIS PREVENTS: the old figure, 0.0012, priced that step at 10,814 MiB, so a disk with 11 to 24 GB free
#: passed the door's disk check and then filled during the dynamics' reverse.
SPILL_MIB_PER_CELL_LEVEL = 0.0028
MEASURED_FROM = ("gfs_v17 windows of 2 steps from GFS 2024-05-21 00Z, physics chunks of 2,048 columns, strict physics: "
                 "x1.40962 (120 km) and x1.163842 (60 km), 55 levels, on a 32 GB and a 96 GB card (1 December 2026)")
#: the share of the card's free memory the dynamics' reverse tape may hold on the card
TAPE_SHARE = 0.15
#: What one more seed lane holds on the card.  The lanes of a batch share the window's replay and tapes; each keeps
#: its own gradients while a reverse phase runs (woof.hex.ad.compiled.engine reverse_many: one gradient map a lane).
#: The largest map is the dynamics reverse's: ``cell_level_arrays`` arrays of cells x levels, one of the species
#: (n_species x cells x levels), ``cell_interface_arrays`` of cells x (levels + 1) and ``edge_level_arrays`` of
#: edges x levels, binary64, counted by size at each lane's read (adjoint-test, 240 km, 2 and 3 lanes): 198.0 MiB a
#: lane there, and about as much again outside CuPy's pool while that reverse runs (the third lane added 198 MiB
#: in the pool and 213 MiB outside it, 411 in all, priced 416 with the margin), so ``copies`` 2.  The physics
#: reverse, where the window peaks at 240 km, held the same with 1, 2 and 3 lanes (largest holds 22,823, 22,786 and
#: 22,796 MiB).  Only the dynamics' tape batch (AD_TAPE_BATCH lanes) is on the card at once.
#: THE BREAKAGE THIS PREVENTS: the old allowance charged each lane a whole dynamics tape (4,850 MiB at 240 km, 12
#: times what a lane holds), so once the price carried the reverse's stacks, adjoint-test at 240 km on a 32 GB card
#: dropped from 3 seeds at a time to 2.  Before it, an unbounded seed batch on a 16 GB card stopped allocating in FCT
#: on its second lane (3 December 2026); the window still halves a batch that runs out of card memory.
LANE_GRADIENTS = {"cell_level_arrays": 29, "species_arrays": 1, "cell_interface_arrays": 4, "edge_level_arrays": 1,
                  "word_bytes": 8, "copies": 2}
#: The doors that take --check-all: each exported sensitivity field, or each multiplier with a gradient, checked
#: alone against its own forward ladder (without it: the largest, and the rest are not offered).
CHECK_ALL_DOORS = ("sensitivity", "param-grad")
#: The size of a sensitivity field's own check direction at its peak at h = 1, as a share of the field's
#: root-mean-square at the start: the theta check's 1 K at its peak is about 1/300 of theta_m.
FIELD_STEP = 1.0 / 300.0
#: The largest size a sensitivity field's own check may go to (h, in units of FIELD_STEP of the field's root-mean-square
#: at its peak) when fewer than two sizes up to the ladder's first resolve the field: 30 is a tenth of the
#: root-mean-square, for vapour about 0.5 g/kg, the latent heat of 1.3 K, the theta check's own size.
#: THE BREAKAGE THIS PREVENTS: temperature carries a mean of 300 K, so 1/300 of its root-mean-square is a 1 K step;
#: vapour and vertical momentum carry no such mean, and the same share is 0.02 g/kg and 2e-5 kg m-2 s-1. Surface
#: pressure over a 300 km circle (120 km mesh, 3 steps) has a noise floor of 2.6e-3 Pa: vapour needed h 0.47 and 1.5
#: to read two sizes and vertical momentum 3.9 and 12.4, and the sizes stopped at 1. Both fields read NOT JUDGEABLE,
#: so a gradient whose temperature, density and wind fields all agreed was withheld whole and hillclimb's aim had no
#: gradient to read.
FIELD_REACH = 30.0
#: sensitivity: the sizes at which the derivative is judged right or wrong, along one direction over every field, in the
#: binary64 comparison forward, largest first; the third is run only when the first two do not decide. h = 1 is 1 K at the
#: temperature gradient's peak, as in the full check. Small enough for GFS v17's boundary layer to be linear: alone in
#: quadruple precision (120 km, 19 Dec 2026) its worst 25 columns met their derivative below 0.1 to 0.00001 K. Large enough to
#: be read: on the 240 km window the forward, its cloud sub-columns and microphysics' switches held, gave 1.00002 to
#: 1.00004 of the prediction from 1e-8 to 1e-5 K, and at 1e-4 K a switch elsewhere in the physics was crossed (2.50 up, 2.09 down).
RIGHT_SIZES = (1.0e-5, 1.0e-6, 1.0e-7)
#: param-grad's, as 1 +/- h on a multiplier. From 1e-5 up the forward with its switches held past their own state stopped (theta's
#: and the vapour's multiplier, 240 km, 2 steps, 19 Dec 2026); at 1e-6 it gave 0.999962 and 1.000008 of the prediction
MULTIPLIER_RIGHT_SIZES = (1.0e-6, 1.0e-7, 1.0e-8)
#: the sizes at which --check one reads how far the gradient holds (gfs_v17_verdict.reach): the size of an edit, 1 K, and
#: a third of it; along the temperature part alone, which is what an edit moves
REACH_SIZES = (1.0, 10.0 ** -0.5)
#: the share of the predicted change the temperature part carries in that direction (the edits of `hillclimb
#: investigate` and of the aim are temperature edits); the other fields have the rest in equal parts, each at most at
#: h = 1 of its own check
ONE_CHECK_TEMPERATURE_SHARE = 0.6
#: a field with less than this share of the predicted change is reported as not reached by the one direction: an error
#: of a fifth in it would stay inside the bar
ONE_CHECK_LEAST_SHARE = 0.05
#: Columns in a physics chunk when --chunk-cols is not given: the size the measured rows ran.
DEFAULT_CHUNK = 2048
#: WOOF_HEX_GFS_V17_OFFLOAD: 1 keeps the dynamics' reverse on the host and in files whatever the card, 0 never does.
OFFLOAD_ENV = "WOOF_HEX_GFS_V17_OFFLOAD"
#: WOOF_GFS_V17_ANALYTICAL_AD=1 (the fast adjoint; experimental, off by default) keeps a copy of the window's start
#: state on the card for the whole window (woof.hex.ad.gfs_v17_window.WindowPhysics: columns x levels x 5,500 bytes,
#: the window's own figure) whenever the card has 60 GiB or more and the copy leaves 24 GiB free (the window's own
#: rule), with up to 200,000 columns in chunks. The door adds that copy to its price, and a little more a step past
#: 2 steps. THE BREAKAGE THIS PREVENTS: 60 km, 2 steps, chunks of 2,048 columns, priced at 87,562 MiB without the
#: copy and admitted on a 96 GB card (97,252 MiB free), ran out of card memory at a 97,095 MiB peak after 1,217 s
#: (rented machine, 2 Dec 2026). With the copy the price reads 137,192 MiB at 60 km, 2 steps. Measured beside it:
#: the builder's same window held 136,673 MiB in its reverse at 2 steps, 153,684 at 18 and 159,970 at 60 on a
#: 179 GiB card (ad3x_60km_*step_stab1.json); the fast path at 120 km, 2 steps, peaked at 29,899 MiB before a
#: separate stop in its reverse, and the price there reads 41,780 MiB.
FAST_AD_ENV = "WOOF_GFS_V17_ANALYTICAL_AD"
FAST_RECORD_BYTES_PER_COLUMN_LEVEL = 5500
FAST_RECORD_HEADROOM_MIB = 24 * 1024
FAST_LARGE_CARD_MIB = 60 * 1024
FAST_RESIDENT_MAX_CHUNKED_COLUMNS = 200_000
#: the card growth a step past 2 steps, per column and level: the builder's 60 km peaks (x1.163842, 55 levels)
#: from 2 to 18 steps, then from 18 to 60 steps
FAST_STEP_MIB_TO_18 = (153_684 - 136_673) / 16 / (163_842 * 55)
FAST_STEP_MIB_PAST_18 = (159_970 - 153_684) / 42 / (163_842 * 55)
_OFF_WORDS = ("0", "false", "no", "off")

#: Words of the plan route that gfs_v17's window does not take, with the reason the door prints.
NOT_HERE = (
    ("row", None, "--row: gfs_v17 is made for the mesh (--mesh); the door table's rows are the hrrrv5 plan route's"),
    ("plan", None, "--plan: gfs_v17's window records its own forward from --init; a recorded plan package is the "
                   "hrrrv5 plan route's"),
    ("hrrrv5_rules", "shipped", "--hrrrv5-rules: hrrrv5's window rules"),
    ("record_route", None, "--record-route: the hrrrv5 recorder's kernel forms"),
    ("cumulus", None, "--cumulus: gfs_v17 runs its own convection (SAMF deep and shallow)"),
    ("tempo_image", "shipped", "--tempo-image: hrrrv5's taped TEMPO image"),
    ("inner_model", "full", "--inner-model: the hrrrv5 plan route's reduced and simple linear models"),
    ("inner_model_keep", None, "--inner-model-keep: the hrrrv5 plan route's reduced linear model"),
    ("case", None, "--case: a limited-area case; gfs_v17's window is global"),
    ("rank_plans", None, "--rank-plans: rank plans of the hrrrv5 plan route"),
    ("gradient_plan", None, "--gradient-plan: a companion mesh's hrrrv5 plan"),
    ("radiation_seed", None, "--radiation-seed: hrrrv5's radiation seeding"),
    ("boundary_layer", None, "--boundary-layer: the hrrrv5 rows' boundary-layer routes"),
    ("objectives", None, "--objectives: one objective a command on gfs_v17"),
    ("checked_forward", False, "--checked-forward: the plan route's recorded-forward comparison"),
    ("keep_forward", None, "--keep-forward: the plan route's loaded program"),
    ("cloud_derivative", None, "--cloud-derivative: the 3 km storm row's cloud derivative routes"),
    ("first_gradient", None, "--first-gradient: the plan route's recording"),
    ("plant_error", None, "--plant-error: the plan route's planted backward code"),
    ("directions", None, "--directions: the plan route's direction table (gfs_v17 checks the bump direction)"),
    ("strict_from", None, "--strict-from: the plan route's kept strict check"),
    ("rank_plans", None, "--rank-plans: rank plans of the hrrrv5 plan route"),
)


class GfsV17DoorError(RuntimeError):
    """A gfs_v17 derivative door refused, with the reason named; nothing ran on a card."""


def wants(args: argparse.Namespace) -> bool:
    """True when the command asks for the gfs_v17 suite on the default back end (the window of the coupled step)."""
    return (getattr(args, "suite", None) == SUITE and getattr(args, "ad_backend", "plan") == "plan"
            and (getattr(args, "reverse", None) in (None, "window")))


def refuse_words(args: argparse.Namespace, door: str) -> None:
    for name, default, why in NOT_HERE:
        value = getattr(args, name, default)
        if value not in (default, None, False) and value != default:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: {why}; not a word of the gfs_v17 window. Nothing ran")
    if getattr(args, "record_ranks", 1) not in (None, 1):
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --record-ranks: the gfs_v17 window runs on one card")
    gm = getattr(args, "gradient_mesh", None)
    if gm not in (None, "auto", "native"):
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --gradient-mesh {gm}: the gradient is taken on the mesh "
                              "itself (native)")
    if getattr(args, "physics_mode", None) not in (None, "exact"):
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --physics-mode {args.physics_mode}: the window is of the "
                              "strict (binary64) GFS physics and the recorded forward")
    cards = getattr(args, "cards", None)
    if cards and len([c for c in str(cards).split(",") if c.strip()]) > 1:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --cards {cards}: the gfs_v17 window runs on one card (the "
                              "physics runs in column chunks to fit it); pass --card N")
    if door == "param-grad" and getattr(args, "params", None):
        raise GfsV17DoorError("param-grad --suite gfs_v17: --params: gfs_v17's parameters are the multipliers of "
                              "the physics tendencies (" + ", ".join(PARAMS) + "), all reported; no table is read")
    # THE BREAKAGE THIS PREVENTS: --dot-directions -1 ran no whole-state pair and --proof printed PASS over zero
    # pairs on an adjoint whose vertical momentum was 3 per cent off (0 read as 1 by the 'or 1' below it).
    given_dirs = getattr(args, "dot_directions", None)
    if given_dirs is not None and int(given_dirs) < 1:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --dot-directions {given_dirs}: the whole-state transpose "
                              "reads at least one random direction. Nothing ran")
    if getattr(args, "check_all", False) and door not in CHECK_ALL_DOORS:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --check-all is a word of " + " and ".join(CHECK_ALL_DOORS)
                              + f"; {door} " + ("checks every field it writes already" if door == "tangent"
                                                else "writes no field") + ". Nothing ran")
    if getattr(args, "check", "full") == "one":
        # each of these asks for a fuller check than the one direction gives
        more = [w for w, on in (("--proof", getattr(args, "proof", False)), ("--check-all", getattr(args, "check_all", False)),
                                ("--taylor", getattr(args, "taylor", None))) if on]
        if door != "sensitivity" or more:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --check one is sensitivity's short check, one direction over every "
                                  "field at two or three fixed sizes and the temperature at the size of an edit; " + (f"it does not go with {', '.join(more)}" if more else
                                                                           f"{door} has no short check") + ". Nothing ran")
    if getattr(args, "dot_redraw", False):
        from .. import ad_doors as _doors
        from .. import dot_bar as _dot_bar
        need = int((_dot_bar.bar_of(_doors.load_table()).get("drift") or {}).get("min_directions") or 8)
        given = int(getattr(args, "dot_directions", None) or 1)
        if given < need:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --dot-redraw judges {need} or more random pairs, each "
                                  f"read at two sizes: give --dot-directions {need} or more (given {given}). "
                                  "Nothing ran")
        if getattr(args, "proof", False):
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --proof holds every random pair to the bar and "
                                  "--dot-redraw judges them on the window's measured rounding: give one. Nothing ran")
    if getattr(args, "branch_judge", False) and door not in BRANCH_JUDGE_DOORS:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --branch-judge is a word of " + " and ".join(BRANCH_JUDGE_DOORS)
                              + f": {door}'s check reads every field it writes on the same forwards, and those "
                              "readings have no smooth-column form yet. Nothing ran")
    metric = getattr(args, "metric", None)
    if metric is not None and metric not in METRICS:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --metric {metric!r}: the gfs_v17 window offers "
                              + ", ".join(sorted(METRICS)) + ". Nothing ran")
    if metric in COLUMN_METRICS and getattr(args, "levels", None):
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --levels with --metric {metric}: {metric} is the weight of "
                              "the whole column; drop --levels. Nothing ran")


# ----------------------------------------------------------------------------------------------------- the case
def find_start(init: Path, explicit: Path | None) -> Path | None:
    """The gfs_v17 start's surface and land file (``<physics-init>.gfs_v17.nc``) for ``init``."""
    if explicit is not None:
        return Path(explicit)
    init = Path(init)
    folder = init if init.is_dir() else init.parent
    near = [init.with_name(init.name + ".gfs_v17.nc")] if init.is_file() else []
    for root in (folder, folder.parent):
        near += sorted(root.glob("*.gfs_v17.nc"))
    return next((p for p in near if p.is_file()), None)


def resolve_case(args: argparse.Namespace, door: str) -> dict:
    """--init: a woof hex global run folder holding init/init.nc (or that init file); the start file beside it
    (or --gfs-start), the start time from the init.  The run folder's plan names the forecast whose start the
    window steps (Run.build refuses an init with no plan beside it)."""
    from .. import ad_doors as D
    raw = getattr(args, "init", None)
    if raw is None:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --init INIT is needed: the window steps your forecast's "
                              "own start, so INIT is the run folder of a woof hex global run with "
                              "--physics-suite gfs_v17 (or the init.nc inside it). Nothing ran")
    init = Path(raw).expanduser()
    if init.is_dir():
        for cand in (init / "init" / "init.nc", init / "init.nc"):
            if cand.is_file():
                init = cand
                break
    if not init.is_file():
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --init {raw}: no init file there. Nothing ran")
    start = find_start(init, getattr(args, "gfs_start", None))
    when = D._init_xtime(str(init))
    if when is None:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: {init} carries no xtime (the start time). Nothing ran")
    return {"init": init, "start": start, "start_time": when}


def ensure_start(case: dict, out: Path) -> Path:
    """The gfs_v17 start file, made by the start door when none lies beside the init."""
    if case["start"] is not None and Path(case["start"]).is_file():
        return Path(case["start"])
    from .. import gfs_v17_start as S
    dest = out / "start" / "physics-init.nc"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for p in dest.parent.glob("physics-init.nc*"):
        p.unlink()
    print(f"woof hex: gfs_v17: no start file beside {case['init']}: making it with the gfs_v17 start door "
          f"({S.companion_path(dest).name})", flush=True)
    S.prepare_gfs_v17_init(case["init"], dest, None, case["start_time"].strftime("%Y-%m-%d_%H:%M:%S"))
    case["start"] = S.companion_path(dest)
    return case["start"]


def forecast_step(mesh_name: str, facts: dict) -> tuple[float, str]:
    """The step the forecast runs gfs_v17 at on this mesh: the global door's (data/global-runs.v1.json: the mesh's
    nominal spacing, MPAS's 6 s per km dividing the radiation interval, under the arm's cap if it has one); a mesh
    the table does not hold takes hex's rule on the grid's own spacing. THE BREAKAGE THIS PREVENTS: the row rule on
    the grid's nominalMinDc gave 450 s at 120 km, where the gfs_v17 forecast steps 720 s, so the window was of a
    different step than the forecast's."""
    from . import rows as R
    try:
        from .. import global_door as G
        from ..mpas_defaults import default_dt_seconds
        mesh = (G.load_table().get("meshes") or {}).get(mesh_name)
        if mesh is not None:   # gfs_v17 calls radiation every 3600 s (fhswr), the interval the step divides
            step = default_dt_seconds(float(mesh["nominal_dx_m"]), radiation_seconds=RADIATION_S)
            return float(step["dt_seconds"]), (f"the forecast's step for {mesh_name}: 6 s per km of "
                                               f"{float(mesh['nominal_dx_m']) / 1000:g} km, dividing gfs_v17's "
                                               f"{RADIATION_S:g} s radiation interval")
    except (ImportError, KeyError, ValueError, TypeError):
        pass
    return R.default_dt(facts.get("nominal_dc_m"), RADIATION_S), "hex's rule on the grid's nominalMinDc"


RADIATION_S = 3600.0


def whole_mesh_cell_area(area) -> bool:
    """Hand the engine the whole mesh's cell areas, so every column chunk's GSL drag takes the GFS resolution row the
    forecast takes (woof.core.gfs_v17_whole_mesh: the row is chosen from the mean cell area of the columns the
    drag is built on). THE BREAKAGE THIS PREVENTS: the window builds the drag once per column chunk, so on a mesh
    whose cells vary in size (a variable-resolution or regionally refined global mesh) a chunk of small cells chose
    another resolution row than the forecast did, and the window was of a different drag than the forecast's.
    False on an engine without the module (its drag reads the chunk's own cells)."""
    try:
        from woof.core import gfs_v17_whole_mesh as whole
    except ImportError:
        return False
    whole.clear()
    whole.register(cell_area=np.asarray(area, np.float64))
    return True


# ----------------------------------------------------------------------------------------------------- memory
#: The window's card memory under the long-window stabilisation (WOOF_AD_STABILIZE, the 6h preset): its binary64
#: gradient accumulation, its binary64 tracers in the carried pool and its trajectory weights raise both phases.
#: Measured, 60 km x1.163842 L55, 2 steps, WOOF_AD_STAB_PRESET=6h, 96 GB card, 9 Dec 2026: priced 87,562 MiB with
#: the tape on the card and admitted; the reverse of the first step stopped out of card memory with 94,661,163,520
#: bytes held and 216,268,800 more asked (fct_horizontal_low_order_scale_elem_v841). THE BREAKAGE THIS PREVENTS: that
#: run, after 32 minutes of build, forward and tangent; with the factor its tape goes to the host (host offload).
STAB_MEMORY_FACTOR = 1.15


def stab_memory_factor(env=None) -> float:
    """STAB_MEMORY_FACTOR when the environment turns the stabilisation on (WOOF_AD_STABILIZE or a preset), else 1.0
    (the price is unchanged)."""
    try:
        from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
    except ImportError:
        return 1.0
    return STAB_MEMORY_FACTOR if AdStabilizationPolicy.from_env(env).enabled else 1.0


def noahmp_adjoint_mib(chunk_cols: int) -> float:
    """Card memory of the Noah-MP adjoint over one physics chunk of ``chunk_cols`` columns (MiB): NOAHMP_AD."""
    m = NOAHMP_AD
    cols = max(int(chunk_cols), 0)
    sweep = min(cols, m["sweep_columns"])
    threads = -(-sweep // m["block"]) * m["block"]
    tape = threads * m["tape_nodes"] * (m["node_bytes"] + m["word_bytes"])
    arrays = m["column_words"] * m["word_bytes"] * (m["chunk_copies"] * cols + m["sweep_copies"] * sweep)
    return (tape + arrays) / 2**20


def thread_stack_mib(threads: int | None = None, *, tangent: bool = False, reverse: bool = True) -> float:
    """What the window's larger thread stacks hold on a card that keeps ``threads`` threads resident (MiB):
    THREAD_STACK for a run with a tangent and/or a reverse; the measured card's count when ``threads`` is None."""
    s = THREAD_STACK
    frame = max(s["base_bytes"], s["reverse_bytes"] if reverse else 0, s["tangent_bytes"] if tangent else 0)
    n = s["fallback_threads"] if not threads else int(threads)
    return (frame - s["base_bytes"]) * n / 2**20


def card_resident_threads(card: str) -> int | None:
    """The card's SMs times the most threads an SM keeps resident (the threads CUDA keeps a stack for), or None when
    the card cannot be read.  ``card`` is the door's card (counted inside CUDA_VISIBLE_DEVICES when one is set)."""
    try:
        import cupy as cp
        visible = [c.strip() for c in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if c.strip()]
        index = visible.index(str(card)) if visible else int(card)
        p = cp.cuda.runtime.getDeviceProperties(index)
        return int(p["multiProcessorCount"]) * int(p["maxThreadsPerMultiProcessor"])
    except Exception:                                                  # noqa: BLE001 - priced with the fallback
        return None


def need_card_mib(cells: int, edges: int, levels: int, chunk_cols: int, offload: bool = False,
                  tangent: bool = False, stab: float = 1.0, reverse: bool = True, threads: int | None = None) -> int:
    """The card memory the window needs (MiB): the suite's tables and the larger of its two phases: one physics chunk
    with its twins (and, in a reverse, the Noah-MP adjoint: NOAHMP_AD), or the dynamics' reverse of one step with its
    tape on the card, or kept on the host and in files (``offload``), beside what the physics' reverse of the step
    after it still holds (MEMORY's kept_physics_mib_per_column); and the
    derivative kernels' larger thread stacks, which stay through both phases (THREAD_STACK, for ``threads`` resident
    threads).  ``reverse`` False is the tangent door, which runs no adjoint."""
    m = MEMORY
    dyn = dynamics_card_mib(cells, edges, levels, offload, tangent, stab)
    cols = min(chunk_cols, cells)
    phys = m["physics_mib_per_column"] * cols * stab + (noahmp_adjoint_mib(cols) if reverse else 0.0)
    kept = m["kept_physics_mib_per_column"] * cols * stab if reverse else 0.0
    stacks = thread_stack_mib(threads, tangent=tangent, reverse=reverse)
    return int(math.ceil((m["fixed_mib"] + stacks + max(dyn + kept, phys)) * m["margin"]))


def dynamics_card_mib(cells: int, edges: int, levels: int, offload: bool = False, tangent: bool = False,
                      stab: float = 1.0) -> float:
    """The dynamics' phase of need_card_mib (MiB, before the margin): what the reverse of one step holds on the card
    over the suite's tables and the thread stacks, with the step's tape on the card or kept on the host and in files
    (``offload``), or the tangent-linear run where that is larger (``tangent``), times the stabilisation factor."""
    m = MEMORY
    size = (cells + edges) * levels
    dyn = m["offload_mib_per_cell_level" if offload else "tape_mib_per_cell_level"] * size
    if tangent:   # the tangent-linear run of the dynamics, which has no host offload
        dyn = max(dyn, m["tangent_mib_per_cell_level"] * size)
    return dyn * stab


def dynamics_free_bytes(cells: int, edges: int, levels: int, offload: bool = False, tangent: bool = False,
                        stab: float = 1.0, lanes_mib: int = 0) -> int:
    """The free card memory (bytes) the window wants before each dynamics reverse (gfs_v17_window.Window
    ad_dynamics_bytes): the price's dynamics phase with its margin, and the extra seed lanes' gradients of a batched
    reverse (``lanes_mib``, batch_card_extra_mib). The price takes the larger of the physics and the dynamics, never
    both: the window gives back what the physics left warm on the card until this much is free. THE BREAKAGE THIS
    PREVENTS: gfs_v17_window.physics_trim_floor (120 km, 2 steps, a 32 GB card, 18 Dec 2026)."""
    mib = dynamics_card_mib(cells, edges, levels, offload, tangent, stab) * MEMORY["margin"] + int(lanes_mib)
    return int(math.ceil(mib)) * 2**20


def fast_ad_on(env=None) -> bool:
    """True when WOOF_GFS_V17_ANALYTICAL_AD asks for the fast adjoint."""
    env = os.environ if env is None else env
    return str(env.get(FAST_AD_ENV, "")).strip().lower() in ("1", "true", "yes", "on")


def fast_record_mib(cells: int, levels: int, steps: int, chunk_cols: int, total_mib: int | None,
                    free_mib: int | None, env=None) -> int:
    """The card memory the fast adjoint adds to the window (MiB): its copy of the window's start kept on the card,
    and the growth a step past 2. 0 when the switch is unset, when WOOF_GFS_V17_FAST_CKPT=0 or
    WOOF_GFS_V17_KEEP_AD_GPU=0 keep the copy on the host, or when the window's own rule would not put it on this
    card. The door reads free memory before the window starts, at least what the window reads later, so it counts
    the copy whenever the window could keep it on the card."""
    env = os.environ if env is None else env
    if not fast_ad_on(env):
        return 0
    if (str(env.get("WOOF_GFS_V17_FAST_CKPT", "1")).strip().lower() in _OFF_WORDS
            or str(env.get("WOOF_GFS_V17_KEEP_AD_GPU", "1")).strip().lower() in _OFF_WORDS):
        return 0
    columns_levels = int(cells) * max(int(levels), 1)
    record = columns_levels * FAST_RECORD_BYTES_PER_COLUMN_LEVEL / 2**20
    if total_mib is not None and total_mib < FAST_LARGE_CARD_MIB:
        return 0
    if free_mib is not None and free_mib < record + FAST_RECORD_HEADROOM_MIB:
        return 0
    if cells > FAST_RESIDENT_MAX_CHUNKED_COLUMNS and 0 < int(chunk_cols) < cells:
        return 0
    past = max(int(steps) - 2, 0)
    growth = columns_levels * (FAST_STEP_MIB_TO_18 * min(past, 16) + FAST_STEP_MIB_PAST_18 * max(past - 16, 0))
    return int(math.ceil((record + growth) * MEMORY["margin"]))


def fast_ad_refusal(door: str, mesh: str, card, need_mib: int, record_mib: int, total_mib: int | None) -> str | None:
    """The one-line refusal when the fast adjoint's window does not fit the card at all; None when it fits."""
    if not record_mib or total_mib is None or need_mib <= total_mib:
        return None
    return (f"{door} --suite gfs_v17 on {mesh} with {FAST_AD_ENV}=1 (the fast adjoint, experimental): the window "
            f"needs about {need_mib:,} MiB of card memory ({need_mib - record_mib:,} MiB for the window and "
            f"{record_mib:,} MiB for the fast adjoint's copy of the window's start, kept on the card); card {card} has "
            f"{total_mib:,} MiB. Unset {FAST_AD_ENV} to run the default adjoint on this card, or use a card with at "
            f"least {need_mib:,} MiB (WOOF_GFS_V17_KEEP_AD_GPU=0 keeps that copy on the host; not measured at this "
            "size). Nothing ran")


def choose_chunk(cells: int, edges: int, levels: int, free_mib: int | None, asked: int | None,
                 reverse: bool = True, threads: int | None = None, tangent: bool = False, stab: float = 1.0) -> int:
    """Columns per physics chunk: --chunk-cols, else DEFAULT_CHUNK (the size the door's price was measured at),
    halved while even the host-offload window would not fit the card's free memory, never under 512. ``stab``: the damped
    reverse's factor on the price; without it a 24 GB card was refused the 120 km window that fits it in smaller chunks.
    THE BREAKAGE THIS PREVENTS: the chunk was sized from a price nobody had measured, and on a large card the
    whole mesh became one chunk, whose twins' tapes do not fit any card (120 km as one chunk ran out of 32 GB)."""
    if asked:
        return min(int(asked), cells)
    chunk = min(cells, DEFAULT_CHUNK)
    def price(c):
        return need_card_mib(cells, edges, levels, c, True, tangent, stab, reverse=reverse, threads=threads)
    sizes = [chunk]
    while sizes[-1] > 512:
        sizes.append(sizes[-1] // 2)
    for size in sizes:
        if free_mib is None or price(size) <= free_mib:
            return size
    # none fits, and the door refuses: a smaller chunk only where the physics is the larger phase (60 km on a 32 GB
    # card went down to 512 columns, four times the physics time, for the same refusal)
    physics = MEMORY["physics_mib_per_column"] * chunk + (noahmp_adjoint_mib(chunk) if reverse else 0.0)
    return sizes[-1] if physics > dynamics_card_mib(cells, edges, levels, True, tangent, stab) else chunk


def plan_card(cells: int, edges: int, levels: int, free_mib: int | None, asked_chunk: int | None,
              word: str | None = None, tangent: bool = False, stab: float = 1.0, reverse: bool = True,
              threads: int | None = None) -> dict:
    """How the window runs on the card: the physics chunk, whether the dynamics' reverse keeps its step on the host
    and in files (host offload), and the card memory that takes. The tape stays on the card when it fits what is
    free; else host offload; ``word`` (WOOF_HEX_GFS_V17_OFFLOAD) 1 or 0 decides it whatever the card."""
    chunk = choose_chunk(cells, edges, levels, free_mib, asked_chunk, reverse, threads, tangent, stab)
    on_card = need_card_mib(cells, edges, levels, chunk, False, tangent, stab, reverse, threads)
    on_host = need_card_mib(cells, edges, levels, chunk, True, tangent, stab, reverse, threads)
    if word in ("0", "1"):
        offload, why = word == "1", f"{OFFLOAD_ENV}={word}"
    elif free_mib is not None and on_card > free_mib:
        offload, why = True, (f"the step's tape on the card would take about {on_card:,} MiB and {free_mib:,} MiB "
                              "is free")
    else:
        offload, why = False, "the step's tape fits the card"
    return {"chunk_cols": chunk, "offload": offload, "why": why, "need_mib": on_host if offload else on_card,
            "need_tape_on_card_mib": on_card, "need_host_offload_mib": on_host}


def parts_fit(cells: int, edges: int, levels: int, free_mib: int | None, threads: int | None = None) -> bool:
    """Whether a dynamics step that does not fit the card whole is reversed in parts on it (gfs_v17_window
    ad_in_parts): beside the suite's tables, the thread stacks and the reverse's own work area the card has room for
    the operation that reads the most.  The physics' tapes are not on the card then (gfs_v17_window
    _drop_convection_tape, _drop_radii_tape), so the whole window's price is not the measure.

    THE BREAKAGE THIS PREVENTS (19 December 2026): measured against the whole price, a card with 24,100 MiB free was
    told that the 120 km step goes through files and was asked for 25 GB of disk a step, where the window reverses it
    in parts on the card and writes none."""
    held = MEMORY["fixed_mib"] + thread_stack_mib(threads) + dynamics_card_mib(cells, edges, levels, True)
    largest = PART_MIB_PER_CELL_LEVEL * (cells + edges) * levels
    return free_mib is not None and free_mib >= held * MEMORY["margin"] + largest


def spill_need_mib(cells: int, edges: int, levels: int) -> int:
    """Disk the host offload writes under OUT/spill for one step (it is removed after each step)."""
    return int(math.ceil(SPILL_MIB_PER_CELL_LEVEL * (cells + edges) * levels))


def batch_host_extra_mib(cells: int, edges: int, levels: int, batch_lanes: int, n_species: int = 10,
                         pool_bytes_per_column: float = 0.0) -> int:
    """Extra host memory (MiB) held by multi-seed adjoint/tangent batching above a single lane:
    each additional concurrent lane budgets five float64 states (covering concurrent ``xbars``, ``xbars_dyn``,
    tendency/physics adjoint buffers ``aatms``/``ascals``, and compact descriptors) PLUS its carried GFS pool
    (``max(pool_bytes_per_column, HOST['mib_per_cell_step'] * 2**20)`` per column, conservatively covering
    large carried pools)."""
    lanes = max(1, int(batch_lanes))
    if lanes <= 1:
        return 0
    state_words = (2 + int(n_species)) * cells * levels + edges * levels + cells * (levels + 1)
    state_mib = (state_words * 8.0) / float(2**20)
    pool_mib = max(float(pool_bytes_per_column) * cells / float(2**20), HOST["mib_per_cell_step"] * cells)
    return int(math.ceil((lanes - 1) * (5.0 * state_mib + pool_mib) + state_mib))


def lane_card_mib(cells: int, edges: int, levels: int, n_species: int = 10) -> float:
    """What one more seed lane holds on the card (MiB): LANE_GRADIENTS."""
    m = LANE_GRADIENTS
    words = ((m["cell_level_arrays"] + m["species_arrays"] * int(n_species)) * cells * levels
             + m["cell_interface_arrays"] * cells * (levels + 1) + m["edge_level_arrays"] * edges * levels)
    return m["copies"] * words * m["word_bytes"] / 2**20


def batch_card_extra_mib(cells: int, edges: int, levels: int, lanes: int, n_species: int = 10) -> int:
    """Additional card memory for the independent gradients in the whole-state reverse sweep."""
    from .gfs_v17_window import AD_TAPE_BATCH
    extra = max(0, min(lanes, AD_TAPE_BATCH) - 1)
    return math.ceil(extra * lane_card_mib(cells, edges, levels, n_species) * MEMORY["margin"])


def choose_ad_batch_lanes(cells: int, edges: int, levels: int, steps: int, avail_mib: int | None,
                          max_lanes: int = 15, n_species: int = 10, pool_bytes_per_column: float = 0.0, *,
                          card_headroom_mib: int | None = None, tape_card_mib: int | None = None,
                          offload: bool = False) -> int:
    """Largest seed batch the host and card can hold. Card headroom is free memory minus the window price.
    A single window still goes through normal admission.
    THE BREAKAGE THIS PREVENTS: a host with room for all 15 seeds admitted them on a 16 GB card, which
    exhausted memory allocating a second lane's FCT gradient.
    """
    cap = max(1, int(max_lanes))
    if avail_mib is None:
        cap = min(4, cap)
    for lanes in range(cap, 1, -1):
        if (card_headroom_mib is not None
                and batch_card_extra_mib(cells, edges, levels, lanes, n_species) > card_headroom_mib):
            continue
        if avail_mib is None or host_need_mib(cells, edges, levels, steps, pool_bytes_per_column,
                                              batch_lanes=lanes, n_species=n_species, tape_card_mib=tape_card_mib,
                                              offload=offload, door="adjoint-test") <= avail_mib:
            return lanes
    return 1


def tape_card_share_mib(free_mib: int | None) -> int:
    """The card share of the dynamics' reverse tape (MiB): TAPE_SHARE of the card's free memory when the door
    started, at least TAPE_CARD_MIN_MIB; the rest of a step's tape is kept in pinned host memory. Where the free
    memory is not known, the least share (the most host memory)."""
    return max(TAPE_CARD_MIN_MIB, int(TAPE_SHARE * free_mib)) if free_mib else TAPE_CARD_MIN_MIB


def host_parts_mib(cells: int, edges: int, levels: int, steps: int, pool_bytes_per_column: float = 0.0, *,
                   batch_lanes: int = 1, n_species: int = 10, tape_card_mib: int | None = None,
                   offload: bool = False, door: str = "param-grad") -> dict:
    """The host memory of the window by part (MiB, before the margin; HOST), as the kernel counts it:
    ``process`` (anonymous through the derivative run: the process, what the door keeps on the host a mesh cell, one
    checkpoint a cell for each of steps + 1, and the states adjoint-test holds for its transpose), ``pinned`` (shared:
    CUDA's pinned host buffers, and in a reverse the dynamics' tape past its card share ``tape_card_mib``, or the host
    offload's step when ``offload``), ``check`` (the anonymous memory the check's comparison forwards hold over
    ``process``), ``pinned_after`` (the pinned memory those forwards run beside: what stays once a reverse has given
    its tape back, or all of it for the tangent door, which runs no reverse) and ``lanes`` (the extra seed lanes of a
    batched adjoint-test, held in its reverse)."""
    h, size = HOST, (cells + edges) * levels
    reverse = door in REVERSE_DOORS
    share = TAPE_CARD_MIN_MIB if tape_card_mib is None else int(tape_card_mib)
    if not reverse:
        tape = 0.0
    elif offload:
        tape = h["offload_mib_per_cell_level"] * size
    else:
        tape = max(0.0, h["tape_mib_per_cell_level"] * size - share)
    pinned = h["pinned_fixed_mib"] + h["pinned_mib_per_cell"] * cells
    return {"process": (h["fixed_mib"] + h["mib_per_cell"] * cells + h["mib_per_cell_step"] * cells * (steps + 1)
                        + (h["states_mib_per_cell"] * cells if door == "adjoint-test" else 0.0)),
            "pinned": pinned + tape,
            "check": (h["check_mib_per_cell"] * cells
                      + (h["held_mib_per_cell_step"] * cells * steps if door in ("sensitivity", "param-grad") else 0.0)),
            "pinned_after": h["pinned_after_mib_per_cell"] * cells if reverse else pinned,
            "lanes": float(batch_host_extra_mib(cells, edges, levels, batch_lanes, n_species, pool_bytes_per_column))}


def host_peak_of(parts: dict) -> float:
    """The window's host peak from its parts (MiB, before the margin): the reverse (its process, the pinned tape and
    the seed lanes, held together) or the check's comparison forwards (the process, what they add and the pinned
    memory they run beside), whichever is larger. Not a sum of the two: the reverse gives its tape back before the
    forwards run (gfs_v17_window._gives_back_pinned_tape)."""
    return max(parts["process"] + parts["pinned"] + parts["lanes"],
               parts["process"] + parts["check"] + parts["pinned_after"])


def host_need_mib(cells: int, edges: int, levels: int, steps: int, pool_bytes_per_column: float = 0.0, *,
                  batch_lanes: int = 1, n_species: int = 10, tape_card_mib: int | None = None,
                  offload: bool = False, door: str = "param-grad") -> int:
    """Host memory of the window (MiB), anonymous and shared (pinned) together at its peak, with the margin
    (host_parts_mib, host_peak_of). ``tape_card_mib`` None prices the least card share of the tape (the most pinned
    host memory)."""
    parts = host_parts_mib(cells, edges, levels, steps, pool_bytes_per_column, batch_lanes=batch_lanes,
                           n_species=n_species, tape_card_mib=tape_card_mib, offload=offload, door=door)
    return int(math.ceil(host_peak_of(parts) * HOST["margin"]))


def host_refusal(door: str, mesh: str, need_mib: int, avail_mib: int, parts: dict, steps: int,
                 tape_card_mib: int | None, offload: bool, lanes: int = 1) -> str:
    """The one-line refusal when the host has less memory available than the window needs, naming its parts."""
    m = HOST["margin"]
    mib = lambda v: f"{math.ceil(v * m):,} MiB"
    reverse = door in REVERSE_DOORS
    held = [f"{mib(parts['process'])} for the process and the window's {steps + 1} checkpoints",
            f"{mib(parts['pinned'])} of pinned host memory"
            + (" with the dynamics' reverse kept on the host (host offload)" if reverse and offload else
               f" with the dynamics' reverse tape past its {int(tape_card_mib or TAPE_CARD_MIN_MIB):,} MiB card share"
               if reverse else "")]
    if parts.get("lanes"):
        held.append(f"{mib(parts['lanes'])} for {lanes} adjoint seed lanes")
    check = parts["process"] + parts["check"] + parts["pinned_after"]
    return (f"{door} --suite gfs_v17 on {mesh}: the window needs about {need_mib:,} MiB of host memory at its peak "
            f"({'in the reverse' if reverse else 'in the tangent run'}: " + ", ".join(held)
            + f"; {mib(check)} in the check's comparison forwards); this host has {avail_mib:,} MiB available. A host "
            "with more memory takes this window; fewer --steps, a coarser mesh or a card with more free memory (a "
            "larger card share of the tape) needs less. Nothing ran")


#: what a card keeps for its own context and the driver when the window plans for its whole memory (--wait-card)
WAIT_CARD_CONTEXT_MIB = 700


def card_room_mib(card: str) -> int | None:
    """The card memory a window gets: what is free, or a card scheduler's share when that is less (MiB; None: not known)."""
    free, share = card_free_mib(card), os.environ.get("WOOF_HEX_CARD_SHARE_MIB", "")
    if not (share.isdigit() and int(share) > 0):
        return free
    return int(share) if free is None else min(free, int(share))


def card_free_mib(card: str) -> int | None:
    from .. import ad_doors as D
    return D.free_mib(card)


# ----------------------------------------------------------------------------------------------------- state
def bump(geometry: dict, nz: int, at: str, level: int, amplitude: float, radius_km: float, width: float):
    from .. import ad_doors as D
    la, lo = (float(x) for x in at.split(","))
    r = D.great_circle_km(la, lo, geometry["latCell"], geometry["lonCell"])
    horiz = np.exp(-0.5 * (r / radius_km) ** 2)
    k = np.arange(nz, dtype=np.float64)
    vert = np.exp(-0.5 * ((k - (level - 1)) / width) ** 2)
    return amplitude * vert[:, None] * horiz[None, :]   # (nz, nc) K


def theta_m(x: dict) -> np.ndarray:
    return np.asarray(x["rho_theta"], np.float64) / np.asarray(x["rho"], np.float64)


RVORD = 461.6 / 287.0


def column_of(dzeta, scalar_names) -> dict:
    """What a column metric needs beyond the state: each layer's thickness in the dycore's height coordinate
    (1/rdzw; rho is the dycore's rho_zz, so rho_zz dzeta is the dry mass of the layer per unit area) and the scalar
    indices that are water mass."""
    names = list(scalar_names)
    return {"dzeta": np.asarray(dzeta, np.float64).reshape(-1),
            "water": [i for i, n in enumerate(names) if n in WATER_MASS]}


def _water_total(x: dict, column: dict) -> np.ndarray:
    s = np.asarray(x["scalars"], np.float64)
    return np.sum(s[column["water"]], axis=0) if column["water"] else np.zeros(s.shape[1:])


def _need_column(name: str, column: dict | None) -> dict:
    if column is None:
        raise GfsV17DoorError(f"--metric {name}: the column's layer thicknesses are needed (column_of)")
    return column


def metric_value(x: dict, name: str, w: np.ndarray, levels: list[int], column: dict | None = None) -> float:
    if name == "ps":
        col = _need_column(name, column)
        rho = np.asarray(x["rho"], np.float64)
        ps = GRAVITY * np.sum(col["dzeta"][:, None] * rho * (1.0 + _water_total(x, col)), axis=0)
        return float(np.sum(ps * w) / np.sum(w))
    if name == "qv":
        f = np.asarray(x["scalars"][0], np.float64)
    else:
        f = theta_m(x)
        if name == "theta":
            f = f / (1.0 + RVORD * np.asarray(x["scalars"][0], np.float64))
    return float(np.sum(f[levels] * w[None, :]) / (len(levels) * np.sum(w)))


def metric_seed(x: dict, name: str, w: np.ndarray, levels: list[int], column: dict | None = None) -> dict:
    """dJ/dx at the window end, in the dycore's prognostic variables (rho, rho_theta, rho_u, rho_w, scalars)."""
    rho = np.asarray(x["rho"], np.float64)
    rt = np.asarray(x["rho_theta"], np.float64)
    qv = np.asarray(x["scalars"][0], np.float64)
    norm = len(levels) * float(np.sum(w))
    g = {k: np.zeros(np.asarray(x[k]).shape, np.float64) for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
    if name == "ps":
        col = _need_column(name, column)
        wz = GRAVITY * col["dzeta"][:, None] * (w / float(np.sum(w)))[None, :]
        g["rho"] = wz * (1.0 + _water_total(x, col))
        for i in col["water"]:
            g["scalars"][i] = wz * rho
        return g
    wl = np.zeros(rho.shape)
    wl[levels] = w[None, :] / norm
    if name == "qv":
        g["scalars"][0] = wl
    elif name == "theta_m":
        g["rho_theta"] = wl / rho
        g["rho"] = -wl * rt / rho**2
    else:
        fac = 1.0 / (1.0 + RVORD * qv)
        g["rho_theta"] = wl * fac / rho
        g["rho"] = -wl * fac * rt / rho**2
        g["scalars"][0] = -wl * (rt / rho) * RVORD * fac**2
    return g


def vdot(a: dict, b: dict) -> float:
    return float(sum(np.sum(np.asarray(a[k], np.float64) * np.asarray(b[k], np.float64)) for k in a if k in b))


def metric_columns(x: dict, name: str, w: np.ndarray, levels: list[int],
                   column: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-column decomposition of ``metric_value`` over the region ``w > 0``: returns
    ``(region_cells, norm_weights, col_values)`` with ``sum(norm_weights * col_values) == metric_value(...)``."""
    wv = np.asarray(w, np.float64).reshape(-1)
    cells = np.flatnonzero(wv > 0.0)
    w_sum = float(np.sum(wv))
    norm_w = wv[cells] / w_sum if w_sum else np.zeros(cells.shape, np.float64)
    if name == "ps":
        col = _need_column(name, column)
        rho = np.asarray(x["rho"], np.float64)[:, cells]
        wt = _water_total(x, col)[:, cells]
        col_vals = GRAVITY * np.sum(col["dzeta"][:, None] * rho * (1.0 + wt), axis=0)
        return cells, norm_w, col_vals
    if name == "qv":
        f = np.asarray(x["scalars"][0], np.float64)[:, cells]
    else:
        f = theta_m(x)[:, cells]
        if name == "theta":
            f = f / (1.0 + RVORD * np.asarray(x["scalars"][0], np.float64)[:, cells])
    return cells, norm_w, np.mean(f[levels], axis=0)


def metric_seed_masked(seed: dict, region_cells: np.ndarray, keep_local_mask: np.ndarray) -> dict:
    """Zero ``seed`` on set-aside columns (keeping ONLY ``region_cells[keep_local_mask]``) without mutating ``seed``.
    Because the weights are NOT renormalised, ``J_full = J_smooth + J_set_aside`` holds identically."""
    drop = region_cells[~np.asarray(keep_local_mask, dtype=np.bool_)]
    out = {k: np.asarray(v, np.float64).copy() for k, v in seed.items()}
    if drop.size == 0:
        return out
    for k in ("rho", "rho_theta"):
        if k in out and out[k].ndim == 2:
            out[k][:, drop] = 0.0
    if "scalars" in out and out["scalars"].ndim == 3:
        out["scalars"][:, :, drop] = 0.0
    return out


def _accepts_branch_record(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if "branch_record" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def axpy(x: dict, h: float, d: dict) -> dict:
    out = dict(x)
    for k, v in d.items():
        out[k] = (np.asarray(x[k], np.float64) + h * np.asarray(v, np.float64)).astype(np.asarray(x[k]).dtype)
    return out


def axpy_f64(x: dict, h: float, d: dict) -> dict:
    out = dict(x)
    for k, v in d.items():
        out[k] = np.asarray(x[k], np.float64) + float(h) * np.asarray(v, np.float64)
    return out


def tendency_dot(adjoint, tendency) -> float:
    """sum(adjoint * tendency) in binary64, each array on the host or on the card. THE BREAKAGE THIS PREVENTS:
    param-grad multiplied the window's adjoint of a tendency (kept on the host between reverses) by the tendency
    table moved to the card, and stopped on "Unsupported type numpy.ndarray" after the first dynamics reverse."""
    host = lambda a: np.asarray(a.get() if hasattr(a, "get") else a, np.float64)
    return float(np.sum(host(adjoint) * host(tendency)))


def stabilised(run) -> bool:
    """woof's adjoint stabilisation is on for the run's window (WOOF_AD_STABILIZE=1)."""
    pol = getattr(getattr(run, "window", None), "stabilize_policy", None)
    return bool(getattr(pol, "enabled", False))


def to_host(tree: dict) -> dict:
    import cupy as cp
    return {k: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else np.asarray(v)) for k, v in tree.items()}


# ----------------------------------------------------------------------------------------------------- build
class Run:
    """One door's window: mesh, start, dycore and physics built, timings and card memory read as it goes.

    A fixed card share below the price of a single adjoint check seed is refused before build.
    THE BREAKAGE THIS PREVENTS: waiting for device-wide free memory could admit a window larger than its
    share and exhaust the card while another process uses its allocation.
    """

    def __init__(self, args: argparse.Namespace, door: str):
        from .. import ad_doors as D
        from . import rows as R
        self.args, self.door = args, door
        self.t0 = time.monotonic()
        self.stages: list[dict] = []
        refuse_words(args, door)
        refuse_missing_samf_nvcc(door)
        if getattr(args, "mesh", None) is None:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --mesh MESH is needed (x1.40962 for 120 km, x1.163842 "
                                  "for 60 km, or a grid file). Nothing ran")
        # a mesh name with no grid file, or a grid the row helpers cannot read, is a refusal in one line.
        # THE BREAKAGE THIS PREVENTS: `--mesh x1.40962` on a machine without that mesh ended in a Python traceback
        # (woof.hex.ad.rows.AdRowError passed through the door) instead of the line that says where to put the grid.
        try:
            self.mesh = R.find_mesh(args.mesh, Path(args.grid) if getattr(args, "grid", None) else None, None)
            self.case = resolve_case(args, door)
            facts = R.mesh_facts(Path(self.mesh["grid"]), self.case["init"])
        except R.AdRowError as error:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: {error}. Nothing ran") from None
        self.cells, self.edges = int(facts["cells"]), int(facts["edges"])
        self.levels = int(facts.get("levels") or 55)
        self.dt, self.dt_rule = ((float(args.dt), "given (--dt)") if getattr(args, "dt", None)
                                 else forecast_step(self.mesh["mesh"], facts))
        self.steps = int(args.steps) if getattr(args, "steps", None) else DEFAULT_STEPS[door]
        if self.steps < 1:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --steps {self.steps}: at least one step")
        ruled = getattr(args, "window_rule", False) and door in LONGEST_SHOWN   # the commands; a caller of Run in Python sets its own
        facts = {"cells": self.cells, "metric": getattr(args, "metric", None) or "theta_m", "chunk": getattr(args, "chunk_cols", None)}
        if ruled:
            if not getattr(args, "steps", None):
                self.steps = default_steps(door, self.dt, **facts)
            set_window_rule(door, self.steps, self.dt, **facts)
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        D.refuse_no_local_gpu()
        self.card = D.card_of(args)
        free = card_room_mib(self.card)
        total = D.total_mib(self.card)
        lease = os.environ.get("WOOF_HEX_CARD_SHARE_MIB", "")   # a card scheduler's share of a shared card, when it says
        free_now = free
        waits = float(getattr(args, "wait_card", 0.0) or 0.0) > 0 and total is not None
        if waits:
            # --wait-card: the window is judged and planned for the memory it waits for, not what another job holds
            # now.  THE BREAKAGE THIS PREVENTS (0.7.15, a shared card with 23,561 MiB free): the window-length rule
            # read the memory free at the start and refused a window that --wait-card would have run once the other
            # job let go, so --wait-card could never wait for a GFS v17 window.
            room = int(total) - WAIT_CARD_CONTEXT_MIB
            free = min(room, int(lease)) if lease.isdigit() and int(lease) > 0 else room
        shown = None
        if ruled:   # now with the card's memory: a small card's windows are shorter
            if not getattr(args, "steps", None):
                self.steps = default_steps(door, self.dt, card_mib=free, **facts)
            set_window_rule(door, self.steps, self.dt, card_mib=free, **facts)
            hours = self.steps * self.dt / 3600.0
            if window_reverse(door, hours, card_mib=free, **facts)["by"] != "user":
                shown = window_run(door, hours, card_mib=free, **facts)
        self.stab_factor = stab_memory_factor()
        self.card_threads = card_resident_threads(self.card)
        plan = plan_card(self.cells, self.edges, self.levels, free, shown.chunk if shown else getattr(args, "chunk_cols", None),
                         "1" if shown else os.environ.get(OFFLOAD_ENV), tangent=door in ("tangent", "adjoint-test"),
                         stab=self.stab_factor, reverse=door in REVERSE_DOORS, threads=self.card_threads)
        if shown:   # as it was run, on a larger card too
            plan["why"] = f"as it was run: {shown.words}"
            os.environ.setdefault(KEEP_TAPES_ENV, "0")
            if free is not None:
                free = min(free, RUN_CARD_MIB)
        self.chunk, self.offload, self.need_mib = plan["chunk_cols"], plan["offload"], plan["need_mib"]
        # the fast adjoint's copy of the window's start on the card (0 with the switch unset: the price is unchanged)
        self.fast_record_mib = fast_record_mib(self.cells, self.levels, self.steps, self.chunk, total, free)
        self.need_mib += self.fast_record_mib
        avail = D.host_available_mib()
        # the dynamics' reverse tape: on the card up to this share of what is free now, the rest in pinned host
        # memory (build sets it on the window; the host price counts the rest)
        self.tape_card_mib = tape_card_share_mib(free)
        self.ad_batch_lanes = 1
        batch_mib = 0
        if door == "adjoint-test":
            self.ad_batch_lanes = choose_ad_batch_lanes(
                self.cells, self.edges, self.levels, self.steps, avail,
                card_headroom_mib=0 if free is None else free - self.need_mib, tape_card_mib=self.tape_card_mib,
                offload=self.offload)
            batch_mib = batch_card_extra_mib(self.cells, self.edges, self.levels, self.ad_batch_lanes)
            self.need_mib += batch_mib
        host_words = {"batch_lanes": self.ad_batch_lanes, "tape_card_mib": self.tape_card_mib,
                      "offload": self.offload, "door": door}
        self.host_parts = host_parts_mib(self.cells, self.edges, self.levels, self.steps, **host_words)
        self.host_need = host_need_mib(self.cells, self.edges, self.levels, self.steps, **host_words)
        # The kernels a first run compiles ahead are other processes' memory, which HOST (read from this process) does
        # not hold. They get what the host has free past this window, and the pool keeps to it.
        from .. import compile_memory as CM
        CM.hold_for_run(self.host_need)
        self.compile_mib = CM.budget_mib(avail)
        self.in_parts = self.offload and parts_fit(self.cells, self.edges, self.levels, free, self.card_threads)
        self.spill_need = (spill_need_mib(self.cells, self.edges, self.levels)
                           if self.offload and not self.in_parts else 0)
        self.price = {"card_need_mib": self.need_mib, "card_total_mib": total, "card_free_mib": free,
                      "chunk_cols": self.chunk, "host_need_mib": self.host_need,
                      "host_parts_mib": {k: int(math.ceil(v * HOST["margin"])) for k, v in self.host_parts.items()},
                      "host_kernel_compile_max_mib": self.compile_mib,
                      "ad_tape_card_share_mib": self.tape_card_mib,
                      "ad_batch_lanes": self.ad_batch_lanes,
                      **({"ad_batch_card_extra_mib": batch_mib} if door == "adjoint-test" else {}),
                      "host_offload": self.offload,
                      "host_offload_why": plan["why"], "need_tape_on_card_mib": plan["need_tape_on_card_mib"],
                      "need_host_offload_mib": plan["need_host_offload_mib"], "spill_need_mib": self.spill_need,
                      **({"fast_ad_record_mib": self.fast_record_mib} if self.fast_record_mib else {}),
                      **({"stabilisation_memory_factor": self.stab_factor} if self.stab_factor != 1.0 else {}),
                      "rule": {**MEMORY, "host": dict(HOST), "spill_mib_per_cell_level": SPILL_MIB_PER_CELL_LEVEL,
                               **({"noahmp_adjoint": dict(NOAHMP_AD)} if door in REVERSE_DOORS else {}),
                               **({"lane_gradients": dict(LANE_GRADIENTS)} if door == "adjoint-test" else {}),
                               "thread_stack_mib": round(thread_stack_mib(
                                   self.card_threads, tangent=door in ("tangent", "adjoint-test"),
                                   reverse=door in REVERSE_DOORS), 1)},
                      "measured_from": MEASURED_FROM}
        how = (f"; a step of the dynamics is reversed in parts on the card, each from a forward of its own "
               f"({plan['why']})" if self.in_parts else
               f"; the dynamics' reverse keeps its step on the host and in files under {self.out / 'spill'} (about "
               f"{self.spill_need:,} MiB of disk a step: {plan['why']})" if self.offload else "")
        back = ", given back when the reverse ends" if door in REVERSE_DOORS else ""
        batch = (f"; up to {self.ad_batch_lanes} adjoint seed lane{'s' if self.ad_batch_lanes != 1 else ''}"
                 if door == "adjoint-test" else "")
        print(f"woof hex {door}: gfs_v17 window on {self.mesh['mesh']} ({self.cells:,} cells, {self.levels} levels), "
              f"{self.steps} steps of {self.dt:g} s from {self.case['start_time']:%Y-%m-%d %H:%M} UTC; physics in "
              f"chunks of {self.chunk:,} columns; card {self.card}: needs about {self.need_mib:,} MiB "
              f"({'free ' + format(free, ',') + ' MiB' if free is not None else 'free memory not readable'}), "
              f"host about {self.host_need:,} MiB at its peak "
              f"({math.ceil(self.host_parts['pinned'] * HOST['margin']):,} MiB of it pinned{back})"
              + (f", and up to {self.compile_mib:,} MiB more while a first run compiles its kernels"
                 if self.compile_mib else "") + f"{how}{batch}",
              flush=True)
        refusal = fast_ad_refusal(door, self.mesh["mesh"], self.card, self.need_mib, self.fast_record_mib, total)
        if refusal:
            raise D.CardMemoryError(refusal)
        if total is not None and self.need_mib > total:
            raise D.CardMemoryError(f"{door} --suite gfs_v17 on {self.mesh['mesh']}: the window needs about "
                                    f"{self.need_mib:,} MiB of card memory even with the physics in chunks of "
                                    f"{self.chunk:,} columns and the dynamics' reverse kept on the host"
                                    + (" (the tangent-linear run, which this door makes, keeps a tangent of the "
                                       "whole step on the card)" if door in ("tangent", "adjoint-test") else "")
                                    + f"; card {self.card} has {total:,} MiB. A card with more memory takes this "
                                    "mesh; a coarser mesh fits this card. Nothing ran")
        if self.offload:
            import shutil
            disk = shutil.disk_usage(self.out).free // 2**20
            if self.spill_need > disk:
                raise D.DiskSpaceError(f"{door} --suite gfs_v17 on {self.mesh['mesh']}: the dynamics' reverse writes "
                                       f"about {self.spill_need:,} MiB a step under {self.out / 'spill'} (the step's "
                                       f"tape does not fit this card) and {disk:,} MiB is free there. Another --out, "
                                       "or a card with more memory. Nothing ran")
        # the host before the card: waiting for the card does not make the host larger
        if avail is not None and self.host_need > avail:
            raise D.HostMemoryError(host_refusal(door, self.mesh["mesh"], self.host_need, avail, self.host_parts,
                                                 self.steps, self.tape_card_mib, self.offload, self.ad_batch_lanes))
        # Waiting for another process cannot enlarge the share the scheduler granted this window.
        if door == "adjoint-test" and lease.isdigit() and 0 < int(lease) < self.need_mib:
            raise D.CardMemoryError(f"{door} --suite gfs_v17: one seed needs about {self.need_mib:,} MiB of card "
                                    f"memory; WOOF_HEX_CARD_SHARE_MIB grants {int(lease):,} MiB. Nothing ran")
        # with --wait-card a window that was run waits for the memory it was run in (its tape share on the card was
        # planned for that room), not only for the priced need
        want = max(self.need_mib, shown.card_mib) if waits and shown else self.need_mib
        if (free_now if waits else free) is not None and want > (free_now if waits else free):
            waited = D.admit_card(self.card, want, float(getattr(args, "wait_card", 0.0) or 0.0))
            self.price["admitted"] = waited

    def watch_card(self) -> None:
        """This process's own card memory, read every 2 s by nvidia-smi (other processes on a shared card are not
        counted): the peak goes in the receipt and the door's price is checked against it."""
        import threading
        from .. import ad_doors as D
        self.card_peak_mib = 0
        self._watching = True

        def loop():
            while self._watching:
                held = sum(D.process_card_mib(os.getpid()).values())
                self.card_peak_mib = max(self.card_peak_mib, held)
                time.sleep(2.0)
        threading.Thread(target=loop, daemon=True).start()

    def stage(self, what: str, t0: float) -> None:
        self.stages.append({"stage": what, "seconds": round(time.monotonic() - t0, 3),
                            "card_peak_mib_so_far": int(getattr(self, "card_peak_mib", 0))})
        print(f"woof hex {self.door}: {what}: {time.monotonic() - t0:.1f} s (card peak so far "
              f"{int(getattr(self, 'card_peak_mib', 0)):,} MiB)", flush=True)

    def build(self) -> None:
        t0 = time.monotonic()
        self.watch_card()
        start = ensure_start(self.case, self.out)
        # the radiation twins read RRTMGP's tables from WOOF_GFS_RADIATION_DATA or the packaged folder, which the
        # fetched tier leaves empty: point them where the forecast's host finds them (fetched, size and sha256
        # checked). THE BREAKAGE THIS PREVENTS: the window's tangent stopped at its first dcyc2t3 on
        # "rrtmgp-data-lw-g128-210809.nc has no unique physics table pin" (120 km, 1 Dec).
        if not os.environ.get("WOOF_GFS_RADIATION_DATA"):
            from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
            os.environ["WOOF_GFS_RADIATION_DATA"] = str(ensure_radiation_data_dir(
                None, year=self.case["start_time"].year))
        from . import gfs_v17_coupled as C
        from . import gfs_v17_window as W
        from .. import ad_doors as D
        # The window steps the forecast's own start: the dycore the forecast door prepares for this run folder
        # (woof.hex.ad.gfs_v17_forecast_start), not one assembled here.
        from . import gfs_v17_forecast_start as FS
        plan = FS.find_plan(Path(self.case["init"]))
        if plan is None:
            raise GfsV17DoorError(f"{self.door} --suite gfs_v17: --init {self.case['init']} is not inside a "
                                  "woof hex global run folder (no global-plan.json beside it). The window "
                                  "steps the forecast's own start, which that plan names: pass the run folder "
                                  "of woof hex global --physics-suite gfs_v17. Nothing ran")
        try:
            handed = FS.hand_over(FS.forecast_command(plan, grid=Path(self.mesh["grid"]), init=Path(self.case["init"]),
                                                      out=self.out / "forecast-start",
                                                      seconds=self.steps * self.dt),
                                  FS.door_environment(plan, Path(self.mesh["grid"])))
            dycore, mesh, pg, prg, names = FS.build_dycore(handed)
        except FS.ForecastStartError as error:
            raise GfsV17DoorError(f"{self.door} --suite gfs_v17: {error}. Nothing ran") from None
        step = float(dycore.config.config_dt)
        if step != float(self.dt):
            if getattr(self.args, "dt", None):
                raise GfsV17DoorError(f"{self.door} --suite gfs_v17: --dt {self.dt:g} is not the forecast's step "
                                      f"on this mesh ({step:g} s); the window steps the forecast. Nothing ran")
            self.dt, self.dt_rule = step, "the forecast door's step for this run folder"
        self.forecast_start = {"plan": str(plan), "scalar_names": list(names), "dt_seconds": step,
                               "config_type": type(dycore.config).__name__}
        from woof.core import gfs_v17_host as _host_module
        if _host_module.registered_start_file():
            start = Path(_host_module.registered_start_file())   # the start file the forecast's host reads
        self.geometry = D.mesh_geometry(Path(self.mesh["grid"]), self.cells, self.edges)
        # the columns' latitude, longitude, terrain and area as the forecast's column seam hands them to its GFS
        # host (the driver's constructor values; the mesh's cell area)
        values = handed["host"]["constructor_values"]
        lat = np.asarray(values["latitude_deg"], np.float64).reshape(-1)
        lon = np.asarray(values["longitude_deg"], np.float64).reshape(-1)
        seam_terrain = np.asarray(values["terrain_height_m"], np.float64).reshape(-1)
        from ..drivers import run_cuda_v841_full_physics_x4 as _proof
        area = np.asarray(_proof._mesh_value(mesh, "areaCell"), np.float64).reshape(-1)
        del handed
        from woof.netcdf_bridge import open_dataset
        with open_dataset(Path(self.case["init"])) as ds:
            ter = seam_terrain
            # GFS's land mask for TEMPO's radii, as the forecast forms it: xland < 1.5 and sea ice under 0.15
            xland = np.asarray(ds.variables["xland"][:], np.float64).reshape(-1)[:self.cells]
            xice = (np.asarray(ds.variables["xice"][:], np.float64).reshape(-1)[:self.cells]
                    if "xice" in ds.variables else np.zeros(self.cells))
        land = ((xland < 1.5) & (xice < 0.15)).astype(np.float32)
        whole_mesh_cell_area(area)
        nlev, dt, when, ncell = self.levels, self.dt, self.case["start_time"], self.cells

        pool_for_columns = W.make_cached_pool_for_columns(
            nlev=nlev, dt=dt, start_time=when, latitude_deg=lat, longitude_deg=lon,
            cell_area_m2=area, terrain_height_m=ter, start_file=str(start), ncell=ncell, numerics="strict",
        )

        self.physics = W.WindowPhysics(pool_for_columns=pool_for_columns, chunk_cols=self.chunk, start_time=when,
                                       land=land)
        # the drag's vertical coordinate as the forecast takes it: from the vertical grid (woof.hex.gfs_v17_drag_coordinate)
        self.physics.drag_rdzw = dycore.atmosphere.vertical.rdzw
        prec = "f32"   # the dynamics and its derivative are binary32 (the dycore's); the GFS physics twins binary64
        self.window = W.Window(dycore, pg, prg, names, self.physics, dt=self.dt, prec=prec)
        # the window's first step reads the diagnostics the start was loaded with, as the forecast's does
        self.window.use_start_diagnostics()
        # the dynamics' reverse tape: on the card up to a share of what was free when the door started, the rest on
        # the host (a 24 GB card has no room for the coupled step's fixed 24 GiB beside the dycore)
        free = self.price.get("card_free_mib")
        if free:
            self.window.ad_tape_bytes = tape_card_share_mib(free) * 2**20   # the share the host price counts past
            self.price["ad_tape_on_card_mib"] = int(self.window.ad_tape_bytes / 2**20)
        # the dynamics' room of the price: before each dynamics reverse the window gives back what the physics' reverse
        # left warm on the card until this much is free (the price holds the larger phase, never both)
        self.window.ad_dynamics_bytes = dynamics_free_bytes(
            self.cells, self.edges, self.levels, self.offload, self.door in ("tangent", "adjoint-test"),
            self.stab_factor, int(self.price.get("ad_batch_card_extra_mib", 0)))
        # host offload (plan_card: the step's tape does not fit the card, or WOOF_HEX_GFS_V17_OFFLOAD=1): the
        # dynamics' reverse keeps its intermediates on the host and in files under OUT/spill
        if self.offload:
            self.window.ad_offload_dir = str(self.out / "spill")
            self.window.ad_offload_prep = True
            self.price["ad_intermediates"] = (
                "on the card, a part of the step at a time" if self.in_parts else
                f"host and files under {self.out / 'spill'} (removed after each step)")
        self.precision = prec
        self.check_precision = str(getattr(self.args, "check_precision", None) or "f32")
        self._f64_shadow = self._f64_built = None
        self._f64_xN = None
        self.f64_parity = None
        self.x0 = {k: self.window.x0[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
        if self.check_precision == "f64":
            # the binary64 comparison forward is cloned from the window as built, before any forward is recorded.
            # THE BREAKAGE THIS PREVENTS: cloned after the recorded forward it stepped every word to NaN at its
            # first or second step (120 km, 2 Dec 2026), so no door gave a verdict with --check-precision f64
            self.f64_shadow()
        elif (self.door in ("sensitivity", "param-grad") and not getattr(self.args, "proof", False)
              and not (self.door == "param-grad" and getattr(self.args, "branch_judge", False))):
            # is the derivative right (derivative_right, multipliers_right)
            # is read in binary64 after the reverse: the window as built waits
            # on the host, so the card holds no second copy of the dynamics through the reverse
            from .f64_comparison import held_bytes, hold_window
            t1 = time.monotonic()
            self._f64_built = hold_window(self.window)
            self.price["binary64_copy_on_host_mib"] = round(held_bytes(self._f64_built) / 2**20)
            self.stage(f"the window as built kept on the host for the binary64 check "
                       f"({self.price['binary64_copy_on_host_mib']:,} MiB)", t1)
        import cupy as cp
        rdzw = dycore.atmosphere.vertical.rdzw
        rdzw = cp.asnumpy(rdzw) if isinstance(rdzw, cp.ndarray) else np.asarray(rdzw)
        self.column = column_of(1.0 / np.asarray(rdzw, np.float64), names)
        self.stage("build (mesh, start, dycore, physics)", t0)

    def forward(self) -> dict:
        t0 = time.monotonic()
        from .compiled import engine as E
        self.window.record_forward(self.steps)
        xN = E.snapshot_dycore_state(self.window.dycore)
        self.xN = {k: xN[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
        self.stage(f"forward, {self.steps} steps recorded", t0)
        return self.xN

    def start_of(self, d: dict, h: float) -> dict:
        """The start the window runs from x0 + h d (exact binary64 under --check-precision f64)."""
        return axpy_f64(self.x0, h, d) if self.check_precision == "f64" else axpy(self.x0, h, d)

    def f64_shadow(self):
        if self._f64_shadow is None:
            from .f64_comparison import F64ComparisonShadow
            t0 = time.monotonic()
            built, self._f64_built = self._f64_built, None
            if built is not None:
                from .gfs_v17_window import release_card
                release_card()
            self._f64_shadow = F64ComparisonShadow(self.window, built)
            self.stage("binary64 comparison shadow", t0)
        return self._f64_shadow

    def check_base(self, jf, j0_f32: float, xN_f32: dict, *, cache_step0_phase1: bool = False) -> tuple[float, dict]:
        """Base (j0, xN) of the comparison forward: unchanged for f32, binary64 base + parity for f64."""
        if self.check_precision != "f64":
            return j0_f32, xN_f32
        if self._f64_xN is None:
            from .f64_comparison import same_model_parity
            t0 = time.monotonic()
            cand_xN = self.f64_shadow().forward_from(
                self.window.x0, self.steps, cache_step0_phase1=cache_step0_phase1,
            )
            self.stage(f"binary64 base forward, {self.steps} steps", t0)
            j0_64 = jf(cand_xN)
            parity = same_model_parity(xN_f32, cand_xN, j0_f32, j0_64)
            self._f64_xN = cand_xN
            self.f64_parity = judge_parity(parity)
            p = self.f64_parity
            print(f"woof hex {self.door}: gfs_v17 binary64 same-model parity: J0_f32={p['J0_f32']:.10f}, "
                  f"J0_f64={p['J0_f64']:.10f} (|diff|={p['abs_diff_J0']:.3e}, rel={p['rel_diff_J0']:.2e}, "
                  f"{p['roundings']:.3g} binary32 roundings of J0, bar {p['bar_roundings']:g}: "
                  f"{'within' if p['within'] else 'NOT WITHIN: it does not stand in for the window, so nothing is judged against it'}); "
                  + ", ".join(f"{k} rel_L2={v['rel_l2']:.2e}" for k, v in p["fields"].items()), flush=True)
        return jf(self._f64_xN), self._f64_xN

    def nudged(self, d: dict, h: float, branch_record=None) -> dict:
        t0 = time.monotonic()
        x = dict(self.window.x0)
        x.update(self.start_of(d, h))
        if getattr(self, "check_precision", "f32") == "f64":
            sh = self.f64_shadow()
            if branch_record is not None and _accepts_branch_record(sh.forward_from):
                end = sh.forward_from(x, self.steps, branch_record=branch_record)
            else:
                end = sh.forward_from(x, self.steps)
            self.stage(f"nudged forward [f64] h={h:g}", t0)
        else:
            if branch_record is not None and _accepts_branch_record(self.window.forward_from):
                end = self.window.forward_from(x, self.steps, branch_record=branch_record)
            else:
                end = self.window.forward_from(x, self.steps)
            self.stage(f"nudged forward h={h:g}", t0)
        return {k: end[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}

    def tangent(self, d: dict) -> dict:
        """Run one tangent. At singleton check width, release the reusable reverse tape workspace first:
        on the 16 GB card a later tangent held 15,470 MiB after the single reverse, versus 13,532 on the first."""
        t0 = time.monotonic()
        if self.door == "adjoint-test" and self.ad_batch_lanes == 1:
            from .compiled.kernels import mpas_dycore_ad
            mpas_dycore_ad.clear_tape_pool()
        out = to_host(self.window.run_tl(d))
        self.stage("tangent-linear", t0)
        return out

    def tangent_many(self, dirs: list[dict]) -> list[dict]:
        if not dirs:
            return []
        if len(dirs) == 1:
            return [self.tangent(dirs[0])]
        win = getattr(self, "window", None)
        if win is not None and hasattr(win, "run_tl_many"):
            t0 = time.monotonic()
            outs = [to_host(v) for v in win.run_tl_many(dirs)]
            self.stage(f"tangent-linear ({len(dirs)} directions)", t0)
            return outs
        return [self.tangent(d) for d in dirs]

    def exact_tangent(self, d: dict) -> dict:
        """Under the stabilisation: the exact tangent of the same window along ``d``.  The window records its forward
        and runs one tangent with the policy off (the derivative twins, phase two and the physics' pool are bound to
        it when the forward is recorded), then has the stabilised policy back; the caller records its forward again
        before any stabilised tangent or adjoint.  The forward itself is the same model either way."""
        from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
        t0 = time.monotonic()
        win = self.window
        op = win.physics_op
        kept = (win.stabilize_policy, op.stabilize_policy, getattr(win, "phase2", None))
        off = AdStabilizationPolicy.disabled(telemetry=False)
        try:
            win.stabilize_policy = off
            op.stabilize_policy = off
            if kept[2] is not None:
                from woof.ad.tempo_gfs.phase2 import TempoPhase2
                from . import tempo_sweep
                nz = int(win.dycore.atmosphere.state.rho.shape[0])
                inner = float(getattr(op, "tempo_inner_seconds", 0.0) or 0.0)
                win.phase2 = tempo_sweep.install(TempoPhase2(nz, win.dt, inner_seconds=inner, stabilize_policy=off,
                                                             runtime=tempo_sweep.shared_runtime(nz)))
            win.record_forward(self.steps)
            out = to_host(win.run_tl(d))
        finally:
            win.stabilize_policy, op.stabilize_policy, win.phase2 = kept
        self.stage("exact tangent-linear (the stabilisation off, for the band)", t0)
        return out

    def adjoint(self, seed: dict) -> dict:
        t0 = time.monotonic()
        out = to_host(self.window.run_ad(seed))
        self.stage("adjoint", t0)
        return out

    def adjoint_many(self, seeds: list[dict]) -> list[dict]:
        if not seeds:
            return []
        if len(seeds) == 1:
            return [self.adjoint(seeds[0])]
        win = getattr(self, "window", None)
        if win is not None and hasattr(win, "run_ad_many"):
            t0 = time.monotonic()
            outs = [to_host(v) for v in win.run_ad_many(seeds)]
            self.stage(f"adjoint ({len(seeds)} seeds)", t0)
            return outs
        return [self.adjoint(s) for s in seeds]

    def receipt(self, extra: dict) -> Path:
        from .. import ad_doors as D
        import cupy as cp
        doc = {
            "schema": "gpuwm-hex.ad-gfs-v17/v1", "door": self.door, "suite": SUITE,
            "what": ("the coupled gfs_v17 step (MPAS dynamics and the GFS v17 physics group, generated tangent-linear "
                     "and adjoint) over a checkpointed window; physics in column chunks"),
            "mesh": self.mesh["mesh"], "grid": str(self.mesh["grid"]), "cells": self.cells, "levels": self.levels,
            "init": str(self.case["init"]), "gfs_start": str(self.case["start"]),
            "start_time": self.case["start_time"].strftime("%Y-%m-%dT%H:%M:%S"),
            "steps": self.steps, "dt_s": self.dt, "dt_rule": self.dt_rule, "window_s": self.steps * self.dt, "precision": self.precision,
            "card": self.card, "card_name": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "memory": {**self.price, "card_peak_mib": int(getattr(self, "card_peak_mib", 0)),
                       "card_peak_how": "this process, nvidia-smi every 2 s",
                       "physics_carried_bytes": int(getattr(self.physics, "peak_carried_bytes", 0)),
                       "host_checkpoint_bytes": int(getattr(self.physics, "checkpoint_bytes", 0)),
                       "host_peak_rss_mib": _rss_peak_mib()},
            "physics_seconds": {k: round(v, 3) for k, v in self.physics.seconds.items()},
            "stages": self.stages, "seconds": round(time.monotonic() - self.t0, 3),
            "coverage": _coverage(),
            **({"check_precision": self.check_precision, "binary64_parity": self.f64_parity}
               if self.check_precision == "f64" else {}),
            "not_carried": not_carried(self.window),
            **({"damped": {"chosen_by": (f"a window longer than {EXACT_WINDOW_H:g} h" if os.environ.get(DAMPED_BY_DOOR_ENV) else
                                         "the environment"), "leaves_out": list(DAMPED_LEAVES_OUT)}} if stabilised(self) else {}),
            **({"ad_preset": _preset_receipt(self.args)} if getattr(self.args, "ad_preset", None) else {}),
            **extra,
        }
        words = not_run_words(self) if self.door in LONGEST_SHOWN else None
        if words:
            if isinstance(doc.get("check"), dict):   # beside its verdict
                doc["check"] = {**doc["check"], "window_not_run_before": words}
            print(f"woof hex {self.door}: gfs_v17: {words}. The check's verdict is all that is known of it", flush=True)
        for line in not_carried_lines(self.door, doc["not_carried"]):
            print(line, flush=True)
        path = self.out / "receipt.json"
        D._write_json(path, doc)
        return path


def _preset_receipt(args) -> dict:
    """The receipt's record of --ad-preset: its name and the policy the window's twins built from it."""
    from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
    return {"name": args.ad_preset, "engine_preset": AD_PRESETS.get(args.ad_preset, args.ad_preset),
            "experimental": True, "policy": AdStabilizationPolicy.from_env().to_dict()}


#: Kernels the window launches that have no derivative rule and need none: a check that writes a flag, and the
#: hand-over's sounding for the hrrrv5 land model (dz8w, qv_curr, t_phy, u_phy, v_phy, p8w), which the gfs_v17
#: physics never reads (its land model takes the GFS pool's own fields).
NO_DERIVATIVE_BY_DESIGN = frozenset({"validate_prep_v841_f32", "prep_noahmp_sounding_v841_f32"})


def not_carried(window) -> dict:
    """What the window's derivative engines did not carry, by name: kernels launched with no derivative rule (but
    the checks of NO_DERIVATIVE_BY_DESIGN) and pointer-table arguments not followed to their rows."""
    kernels = sorted(set(getattr(window, "unruled_kernels", ()) or ()) - NO_DERIVATIVE_BY_DESIGN)
    tables = sorted(f"{k} argument {i}" for k, i in (getattr(window, "unfollowed_tables", ()) or ()))
    return {"kernels_without_a_rule": kernels, "pointer_tables_not_followed": tables}


def not_carried_lines(door: str, found: dict) -> list[str]:
    out = []
    if found.get("kernels_without_a_rule"):
        out.append(f"woof hex {door}: gfs_v17: kernels of the step with no derivative rule (their part of the "
                   "derivative is not in this result): " + ", ".join(found["kernels_without_a_rule"]))
    if found.get("pointer_tables_not_followed"):
        out.append(f"woof hex {door}: gfs_v17: pointer tables the derivative did not follow to their rows (what the "
                   "rows carry is not in this result): " + ", ".join(found["pointer_tables_not_followed"]))
    return out


def _rss_peak_mib() -> int | None:
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except (ImportError, OSError):
        return None


def _coverage() -> dict:
    try:
        from woof.ad.gfs_v17 import step as S
        cov = S.coverage()
        return {"have": len(cov["have"]), "missing": cov["missing"], "stale": cov["stale"]}
    except Exception as error:   # the receipt says why it could not read the engine's account
        return {"error": f"{type(error).__name__}: {error}"}


# ----------------------------------------------------------------------------------------------------- checks
def bars() -> dict:
    from .. import ad_doors as D
    table = D.load_table()
    t = table["thresholds"]
    h = table["doors"]["adjoint-test"].get("taylor_h") or [1.0, 0.3, 0.1, 0.03, 0.01]
    return {"dot_rel": float(t["dot_rel"]), "taylor_best_err": float(t["taylor_best_err"]),
            "zero_nonzero_words": int(t["zero_nonzero_words"]), "taylor_h": [float(x) for x in h],
            "dot_roundings": float(t["self_dot_bar"]["each_within_roundings"]), "table": table,
            "source": "the door table's thresholds (data/ad-doors.v1.json), the bars of the hrrrv5 window; the "
                      "dot in single-precision roundings (thresholds.self_dot_bar); the ladder judged by "
                      "woof.ad.gates.taylor_test"}


def _bars_doc(b: dict) -> dict:
    """The bars for a receipt (without the door table they were read from)."""
    return {k: v for k, v in b.items() if k != "table"}


def judge_parity(parity: dict) -> dict:
    """The binary64 comparison forward's base against the window's binary32 base, judged before any check uses it.

    The documented parity: the measure J0 of the binary64 base within the house's single-precision bar
    (thresholds.self_dot_bar.each_within_roundings, 4) of binary32 roundings of J0 from the binary32 base. Read on
    the forecast's window (120 km, 2 steps of 720 s, theta_m in a 1,500 km circle): 5.6e-9 to 5.9e-9 relative, 0.05
    roundings. The fields' rel_L2 are recorded and not judged: the scalars read 1.9e-2 there (microphysics species
    crossing switches), with every field finite. A base outside the bar makes every comparison of the door NOT
    JUDGEABLE (:func:`parity_refusal`).

    Outside the bar without a fault (120 km, 2 steps, 20 Dec 2026, theta_m in 30 to 45 N, 100 to 80 W, levels 1 to 10): 7.19
    roundings, where one step reads 0.03. One column of the box's 236 carries 95 % of it: rain evaporates there in the second
    step by up to 6e-5 kg/kg more in binary64, after rounding alone changed the first step's rain. The window's own binary32
    forward from a start moved by one rounding or none moves J by 0.6 to 7.1 roundings (six starts), the binary64 one by 4.6 to
    6.6 (four); with that column and two more left out the two forwards read 0.19.

    THE BREAKAGE THIS PREVENTS: the parity was printed and recorded only, so a comparison forward whose theta map was
    3 per cent off (J0 3 per cent off) checked its own 3 per cent wrong tangent and printed PASS under --proof."""
    from .. import dot_bar as DB
    bar = float(bars()["dot_roundings"])
    roundings = float(parity["abs_diff_J0"]) / (DB.EPS32 * max(abs(float(parity["J0_f32"])), 1e-300))
    return {**parity, "roundings": roundings, "bar_roundings": bar, "within": roundings <= bar,
            "rule": "|J0_f64 - J0_f32| within thresholds.self_dot_bar.each_within_roundings binary32 roundings of "
                    "J0_f32; fields recorded, not judged"}


def parity_refusal(run) -> str | None:
    """Why the door's comparisons cannot be judged under --check-precision f64 (None when they can, or under f32)."""
    if getattr(run, "check_precision", "f32") != "f64":
        return None
    p = getattr(run, "f64_parity", None)
    if not p:
        return "the binary64 comparison forward's base was not compared with the window's binary32 base"
    if not p.get("within"):
        return (f"the binary64 comparison forward's base J0 {p['J0_f64']:.10g} is {p['roundings']:.3g} binary32 "
                f"roundings from the window's binary32 base {p['J0_f32']:.10g} (bar {p['bar_roundings']:g}): the two "
                "forwards differ, or rounding alone moves this measure by as much, so no comparison against it judges the "
                "window's derivative")
    return None


def load_fd_bar() -> float:
    from .. import ad_doors as D
    return float(D.load_table()["thresholds"]["fd_tangent_err"])


def realised_change(run: Run, d: dict, g: dict):
    """<g, x(h) - x0> for the start the window really runs from at step h (x0 + h d rounded to the state's words):
    the gradient's first-order change along the step actually taken, for the ladder's per-size derivatives."""
    keys = [k for k in d if k in g and np.any(np.asarray(d[k]))]

    def change(h: float) -> float:
        x = run.start_of(d, h)
        return float(sum(np.sum(np.asarray(g[k], np.float64)
                                * (np.asarray(x[k], np.float64) - np.asarray(run.x0[k], np.float64))) for k in keys))
    return change


def _eval_smooth_ladder(sizes: list[float], j0_s: float, j_at_s, deriv_smooth: float, floor_smooth: float,
                        bar: float, realised_s, proof: bool, n_smooth: int, m_total: int, how: dict) -> dict:
    if math.isfinite(deriv_smooth) and abs(deriv_smooth) == 0.0:
        raw_sm_rows = []
        for h_v in sizes:
            h_f = float(h_v)
            jp_s = float(j_at_s(h_f))
            jm_s = float(j_at_s(-h_f))
            row_s = {"h": h_f, "J_plus": jp_s, "J_minus": jm_s,
                     "dJ_plus": jp_s - j0_s, "dJ_minus": jm_s - j0_s,
                     "centred": (jp_s - jm_s) / (2.0 * h_f), "predicted": 0.0}
            if realised_s is not None:
                rp_s, rm_s = float(realised_s(h_f)), float(realised_s(-h_f))
                row_s["derivative_along_step"] = rp_s / h_f
                row_s["central_derivative"] = (rp_s - rm_s) / (2.0 * h_f)
            raw_sm_rows.append(row_s)
        if V._is_zero_smooth_signal(raw_sm_rows, deriv_smooth, floor_smooth):
            smooth_doc = V._zero_signal_smooth_doc(raw_sm_rows, n_smooth, m_total)
            smooth_doc["ladder"] = {**how, "noise_floor": floor_smooth}
            return smooth_doc
    smooth_doc = V.centred_ladder(j_at_s, j0_s, deriv_smooth, sizes, floor_smooth, bar,
                                  realised=realised_s, proof=proof)
    smooth_doc["ladder"] = {**how, "noise_floor": floor_smooth}
    return smooth_doc


def ladder(run: Run, args, j_at, j0: float, slope: float, seed: dict, xN: dict, bar: float, top: float,
           realised=None, *, branch_ctx: dict | None = None, precision: str | None = None) -> dict:
    """The door's centred ladder (woof.hex.ad.gfs_v17_verdict): sizes from --taylor, or from ``top`` down to the
    window state's noise floor; judged by the house Taylor test.

    ``branch_ctx`` (only with --branch-judge, experimental): each size's two forwards also record their discrete
    branch choices, and when they differ in some columns the ladder is judged again on the columns that kept their
    branches (V.branch_judged_ladder), the full-mesh reading kept beside it; without it the ladder is 0.7.1's."""
    refusal = parity_refusal(run)
    if refusal:   # no forward is run against a comparison model that is not the window's
        print(f"woof hex {run.door}: gfs_v17 check: NOT JUDGEABLE: {refusal}", flush=True)
        return {"verdict": V.NOT_JUDGEABLE, "reason": refusal, "outcome": None, "rows": [], "derivative": slope,
                "bar": bar, "ladder": {"not_run": refusal}}
    # the comparison forwards run in the window state's own precision unless --check-precision f64 is given
    cprec = precision or ("f64" if run.check_precision == "f64" else run.precision)
    proof = bool(getattr(args, "proof", False))
    floor = V.noise_floor(seed, xN, cprec)
    given = V.sizes_given(getattr(args, "taylor", None))
    if given:
        sizes, how = given, {"given": "--taylor", "noise_floor": floor}
    else:
        sizes, how = V.ladder_sizes(top, slope, floor)
    suffix = f" ({cprec} comparison state)" if run.check_precision == "f64" else f" ({run.precision} state)"
    print(f"woof hex {run.door}: gfs_v17 check: centred ladder of {len(sizes)} sizes, h {sizes[0]:g} to "
          f"{sizes[-1]:g} ({2 * len(sizes)} forward runs of the window); noise floor of the measure {floor:.3e}"
          f"{suffix}", flush=True)
    if branch_ctx is None or not _accepts_branch_record(branch_ctx["state_at"]):
        out = V.centred_ladder(j_at, j0, slope, sizes, floor, bar, realised=realised, proof=proof)
        out["ladder"] = how
        return out

    w = branch_ctx["w"]
    metric = branch_ctx["metric"]
    levels = branch_ctx["levels"]
    column = branch_ctx.get("column")
    state_at = branch_ctx["state_at"]
    jf_full = branch_ctx.get("jf") or _jfun(metric, w, levels, column)
    cells, norm_w, col0 = metric_columns(xN, metric, w, levels, column)
    full_cache: dict[float, float] = {}
    col_cache: dict[float, np.ndarray] = {}
    raw_records: list[tuple[float, BR.BranchRecord, BR.BranchRecord]] = []
    any_recorded = False

    for h in sizes:
        h = float(h)
        rp, rm = BR.BranchRecord(), BR.BranchRecord()
        xp = state_at(h, branch_record=rp)
        xm = state_at(-h, branch_record=rm)
        # Always compute full-mesh J via the exact original metric_value reduction
        full_cache[h] = float(jf_full(xp))
        full_cache[-h] = float(jf_full(xm))
        _, _, cp_vals = metric_columns(xp, metric, w, levels, column)
        _, _, cm_vals = metric_columns(xm, metric, w, levels, column)
        col_cache[h] = cp_vals
        col_cache[-h] = cm_vals
        if rp.entries or rm.entries:
            any_recorded = True
        raw_records.append((h, rp, rm))

    full_doc = V.centred_ladder(lambda h: full_cache[float(h)], j0, slope, sizes, floor, bar,
                                realised=realised, proof=proof)
    full_doc["ladder"] = how
    if not any_recorded:
        return full_doc

    diffs_by_size: list[tuple[float, dict]] = []
    for h, rp, rm in raw_records:
        if rp.entries or rm.entries:
            diffs_by_size.append((h, BR.diff_records(rp, rm, cells)))
        else:
            diffs_by_size.append((h, BR.incomplete_diff(cells, "missing_size_branch_record")))

    _, branch_summary = V.select_branch_set_aside(diffs_by_size, cells)
    if isinstance(branch_ctx.get("out_col_cache"), dict):
        branch_ctx["out_col_cache"].update({
            "cells": cells, "norm_w": norm_w, "col0": col0, "col_cache": col_cache,
            "sizes": list(sizes), "full_doc": full_doc, "how": how,
            "branch_summary": branch_summary, "j0": float(j0),
        })
    smooth_mask = ~np.asarray(branch_summary["changed_local_mask"], dtype=np.bool_)
    weight_share = float(np.sum(norm_w[~smooth_mask]))
    j_set_aside = float(np.sum(norm_w[~smooth_mask] * col0[~smooth_mask]))
    val_share = (j_set_aside / float(j0)) if (math.isfinite(float(j0)) and abs(float(j0)) > 1.0e-300) else None

    if branch_summary["changed_count"] == 0:
        smooth_doc = full_doc
        deriv_smooth = float(slope)
        floor_smooth = float(floor)
    elif not np.any(smooth_mask):
        smooth_doc = V._empty_smooth_doc(int(cells.size))
        deriv_smooth = 0.0
        floor_smooth = 0.0
    else:
        seed_smooth = metric_seed_masked(seed, cells, smooth_mask)
        floor_smooth = V.noise_floor(seed_smooth, xN, cprec)
        deriv_smooth = float(branch_ctx["smooth_deriv"](seed_smooth))
        realised_s = branch_ctx["smooth_realised"](seed_smooth) if branch_ctx.get("smooth_realised") else None
        j0_s = float(np.sum(norm_w[smooth_mask] * col0[smooth_mask]))
        j_at_s = lambda h: float(np.sum(norm_w[smooth_mask] * col_cache[float(h)][smooth_mask]))
        smooth_doc = _eval_smooth_ladder(
            sizes, j0_s, j_at_s, deriv_smooth, floor_smooth, bar, realised_s, proof,
            int(np.count_nonzero(smooth_mask)), int(cells.size), how,
        )

    out = V.branch_judged_ladder(
        full_doc, smooth_doc, branch_summary,
        measure_weight_share=weight_share, deriv_full=float(slope), deriv_smooth=deriv_smooth,
        floor_smooth=floor_smooth, bar=bar, proof=proof,
        measure_value_share=val_share, measure_value_set_aside=j_set_aside,
    )
    out["ladder"] = how
    return out


def zero_check(run: Run) -> dict:
    zero = {k: np.zeros_like(np.asarray(v, np.float64)) for k, v in run.x0.items()}
    tl = run.tangent(zero)
    ad = run.adjoint(zero)
    words = int(sum(np.count_nonzero(v) for v in tl.values()) + sum(np.count_nonzero(v) for v in ad.values()))
    return {"nonzero_words": words}


#: what a field file is renamed to when the door's own check of it failed
FAILED_MARK = V.MARK[V.FAIL]


def withhold(door: str, ok, paths: list) -> list[str]:
    """A derivative that did not pass its check is not left under the name a passing one has: each file of ``paths``
    is renamed NAME.FAILED-CHECK.ext (a FAIL, or ``ok`` False) or NAME.NOT-JUDGEABLE.ext (the check could not
    judge) and the door says so; with ``ok`` True, PASS or AGREES TO FIRST ORDER (whose stated agreement is in the
    door's line and its receipt) nothing moves. Returns the names the files have now.
    THE BREAKAGE THIS PREVENTS: sensitivity printed FAIL, returned 3 and left sensitivity.nc and its map where a
    script that never read the exit code would take them for a checked gradient."""
    verdict = ok if isinstance(ok, str) else (V.PASS if ok else V.FAIL)
    out = []
    for p in paths:
        p = Path(p)
        if V.is_offered(verdict) or not p.is_file():
            out.append(str(p))
            continue
        q = p.with_name(f"{p.stem}.{V.MARK[verdict]}{p.suffix}")
        if p.suffix.lower() == ".png" and q.exists():
            n_dup = 2
            while q.exists():
                q = p.with_name(f"{p.stem}.{V.MARK[verdict]}.{n_dup}{p.suffix}")
                n_dup += 1
        p.replace(q)
        out.append(str(q))
        what = "FAILED" if verdict == V.FAIL else "could not judge it (NOT JUDGEABLE)"
        print(f"woof hex {door}: gfs_v17: the check {what}, so {p.name} is kept as {q.name}: it is not a checked "
              "derivative", flush=True)
    return out


def render_own_map(out: Path, render) -> tuple[dict, list[Path]]:
    """``render(folder)`` (ad_doors.render_cell_map into ``folder``) run in a folder this call makes for itself under
    ``out``; its files are then moved to the same places under ``out`` that rendering there directly gives (a file of
    the same name from an earlier run is replaced, as the renderer replaced it), and the returned map document names
    them there. Returns (that document, or {"error": ...} when the renderer failed, and the PNGs it rendered).

    THE BREAKAGE THIS PREVENTS: the door rendered into ``out`` and then listed, and on a check that did not pass
    renamed, every ``map-*/**/*.png`` under ``out``: a map an earlier run left there, or one another writer made in
    the same folder while this one rendered, was renamed NAME.FAILED-CHECK.png or NAME.NOT-JUDGEABLE.png and listed in
    this run's receipt. A signature taken before the render cannot tell who wrote a file; a folder no one else knows
    can."""
    import shutil
    import tempfile
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(dir=out, prefix=".map-render-"))
    own: list[Path] = []
    try:
        try:
            maps = render(private)
        except Exception as error:   # the fields are written; the map's failure is named in the receipt
            return {"error": f"{type(error).__name__}: {error}"}, []
        renames = [(str(private.resolve()), str(out.resolve())), (str(private), str(out))]
        for src in sorted(x for x in private.rglob("*") if x.is_file()):
            dst = out / src.relative_to(private)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix.lower() == ".json":   # a render receipt names the folder it was rendered in
                text = src.read_text(encoding="utf-8")
                for a, b in renames:
                    text = text.replace(a, b)
                src.write_text(text, encoding="utf-8")
            src.replace(dst)
            if dst.suffix.lower() == ".png":
                own.append(dst)

        def moved(value):
            if isinstance(value, str):
                for a, b in renames:
                    if value.startswith(a):
                        return b + value[len(a):]
                return value
            if isinstance(value, list):
                return [moved(v) for v in value]
            if isinstance(value, dict):
                return {k: moved(v) for k, v in value.items()}
            return value
        return moved(maps), own
    finally:
        shutil.rmtree(private, ignore_errors=True)


def random_pair(x0: dict, xN: dict, seed: int) -> tuple[dict, dict]:
    """A random start direction and a random end weight over EVERY prognostic field of the window state (dry
    density, rho theta_m, both momenta, every scalar), for the transpose check: the direction 1e-3 of each field's
    root-mean-square a word, the weight one over that of the end field, so every field weighs alike on both sides.
    A field that is zero everywhere takes neither."""
    rng = np.random.default_rng(int(seed))
    d, w = {}, {}
    for key in sorted(x0):
        a0, aN = np.asarray(x0[key], np.float64), np.asarray(xN[key], np.float64)
        if a0.ndim == aN.ndim == 3:   # the scalars: each species by its own size
            s0 = np.sqrt(np.mean(a0 * a0, axis=(1, 2), keepdims=True))
            sN = np.sqrt(np.mean(aN * aN, axis=(1, 2), keepdims=True))
        else:
            s0, sN = np.sqrt(np.mean(a0 * a0)), np.sqrt(np.mean(aN * aN))
        d[key] = 1e-3 * s0 * rng.standard_normal(a0.shape)
        w[key] = np.where(sN > 0, 1.0 / np.where(sN > 0, sN, 1.0), 0.0) * rng.standard_normal(aN.shape)
    return d, w


#: the gap of the random pair may be this many times the size a random weight of its kind reads from the tangent's
#: own linearity residual (tangent of 3 d over 3 against tangent of d) and still be that rounding
RANDOM_PAIR_FLOORS = 3.0
#: the direction's multiple in the linearity residual: not a power of two, so every word rounds anew
LINEARITY_FACTOR = 3.0


def end_scales(xN: dict) -> dict:
    """One over the root-mean-square of each end field (each species of the scalars by its own), zero for a field
    that is zero everywhere: the sizes :func:`random_pair` gives its end weight."""
    out = {}
    for key in sorted(xN):
        a = np.asarray(xN[key], np.float64)
        s = np.sqrt(np.mean(a * a, axis=(1, 2), keepdims=True)) if a.ndim == 3 else np.sqrt(np.mean(a * a))
        out[key] = np.where(s > 0, 1.0 / np.where(s > 0, s, 1.0), 0.0)
    return out


def _json_num(v: float | None) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _scaled_rms(arr) -> float | None:
    """Overflow/underflow-safe RMS in binary64; returns None when ``arr`` has non-finite values."""
    a = np.asarray(arr, np.float64)
    if a.size == 0:
        return 0.0
    if not np.all(np.isfinite(a)):
        return None
    peak = float(np.max(np.abs(a)))
    if peak == 0.0:
        return 0.0
    scaled = a / peak
    return float(peak * math.sqrt(float(np.mean(scaled * scaled))))


def _tl_input_dtype(run):
    return np.float32 if getattr(run, "precision", "f64") == "f32" else np.float64


def _round_tl_direction(run, d: dict) -> dict:
    """Round a tangent direction ONCE to the window's TL input dtype and widen back to float64 so both
    the tangent-linear pass and the reference dot <d, g> use the exact same represented probe."""
    dt = _tl_input_dtype(run)
    return {k: np.asarray(v, dt).astype(np.float64, copy=True) for k, v in d.items()}


def _scalar_slot_names(run, n_species: int) -> tuple[str, ...]:
    names = getattr(getattr(run, "window", None), "scalar_names", None)
    if not names:
        fs = getattr(run, "forecast_start", None)
        if isinstance(fs, dict):
            names = fs.get("scalar_names")
    if names and len(names) == n_species:
        raw = [str(n) for n in names]
        if len(set(raw)) == len(raw):
            return tuple(raw)
        # Disambiguate colliding species names guarantees strictly unique keys even when input names
        # already contain '#idx' suffixes (e.g. ['qv', 'qv', 'qv#0']).
        counts: dict[str, int] = {}
        for nm in raw:
            counts[nm] = counts.get(nm, 0) + 1
        used: set[str] = set()
        out = []
        for idx, nm in enumerate(raw):
            cand = nm if (counts[nm] == 1 and nm not in used) else f"{nm}#{idx}"
            while cand in used:
                cand = f"{cand}#{idx}"
            used.add(cand)
            out.append(cand)
        return tuple(out)
    return tuple(f"scalars[{i}]" for i in range(n_species))


def _freeze_tree(tree: dict) -> dict:
    return {k: np.array(v, dtype=np.float64, copy=True) for k, v in tree.items()}


def _call_adjoint_many(run, seeds: list[dict]) -> list[dict]:
    if not seeds:
        return []
    fn = getattr(run, "adjoint_many", None)
    if callable(fn):
        return fn(seeds)
    return [run.adjoint(s) for s in seeds]


def _call_tangent_many(run, dirs: list[dict]) -> list[dict]:
    if not dirs:
        return []
    fn = getattr(run, "tangent_many", None)
    if callable(fn):
        return fn(dirs)
    return [run.tangent(d) for d in dirs]


def _tree_matches_shapes(tree, ref: dict, required_keys: list[str]) -> bool:
    if not isinstance(tree, dict):
        return False
    for k in required_keys:
        if k not in tree:
            return False
        try:
            if np.asarray(tree[k]).shape != np.asarray(ref[k]).shape:
                return False
        except Exception:
            return False
    return True


def _safe_vdot(a: dict, b: dict, required_keys: list[str]) -> float:
    if not (_tree_matches_shapes(a, b, required_keys) and _tree_matches_shapes(b, a, required_keys)):
        return math.nan
    total = 0.0
    for k in required_keys:
        ak = np.asarray(a[k], np.float64)
        bk = np.asarray(b[k], np.float64)
        if not (np.all(np.isfinite(ak)) and np.all(np.isfinite(bk))):
            return math.nan
        total += float(np.sum(ak * bk))
    return total if math.isfinite(total) else math.nan


def _safe_roundings(lhs: float, rhs: float) -> float | None:
    from .. import dot_bar as DB
    if not (math.isfinite(lhs) and math.isfinite(rhs)):
        return None
    try:
        got = DB.roundings(lhs, rhs)
    except (ZeroDivisionError, OverflowError, FloatingPointError):
        return None
    return _json_num(got)


def _safe_dot_verdict(pairs: list[tuple[float, float]], table) -> dict:
    """Wrap V.dot_verdict so subnormal opposite-sign pairs (+5e-324 vs -5e-324) that trigger
    ZeroDivisionError inside dot_bar.roundings fail cleanly instead of aborting before a receipt."""
    try:
        return V.dot_verdict(pairs, table)
    except (ZeroDivisionError, OverflowError, FloatingPointError):
        from .. import dot_bar as DB
        bar_spec = DB.bar_of(table)
        bar = float(bar_spec["each_within_roundings"] if isinstance(bar_spec, dict) else bar_spec)
        readings = [_safe_roundings(a, b) if (a is not None and b is not None) else None for a, b in pairs]
        return {"pass": False, "each_within_roundings": bar, "readings": readings,
                "reason": "subnormal or non-finite dot pair could not be divided cleanly"}


def _grade_pair(lhs: float, rhs: float, bar: float, fields: list[str], *, require_positive: bool = False) -> dict:
    from .. import dot_bar as DB
    finite = math.isfinite(lhs) and math.isfinite(rhs)
    denom = max(abs(lhs), abs(rhs)) if finite else 0.0
    rel = (abs(lhs - rhs) / denom) if (finite and denom > 0.0) else (0.0 if (finite and lhs == 0.0 and rhs == 0.0) else None)
    if not finite:
        got = None
        ok = False
        verdict = V.FAIL
    elif lhs == 0.0 and rhs == 0.0:
        got = 0.0
        ok = False
        verdict = V.NOT_JUDGEABLE
    elif require_positive and (lhs <= 0.0 or rhs <= 0.0):
        # At least one side is nonzero while the positive-definite squares pair is non-positive
        # (e.g. +2 vs -2, +5e-324 vs -5e-324, +2 vs 0, or negative norm): measured contradiction -> FAIL.
        got = _safe_roundings(lhs, rhs)
        ok = False
        verdict = V.FAIL
    else:
        got = _safe_roundings(lhs, rhs)
        ok = got is not None and abs(got) <= bar * (1.0 + 1e-12)
        verdict = V.PASS if ok else V.FAIL
    return {"lhs": _json_num(lhs), "rhs": _json_num(rhs), "rel": _json_num(rel), "roundings": _json_num(got),
            "fields": fields, "pass": bool(ok), "verdict": verdict,
            "one_field_fault_read_from": bar * DB.EPS32 * max(len(fields), 1)}


def _slot_dot(a_arr, b_arr) -> float:
    a = np.asarray(a_arr, np.float64)
    b = np.asarray(b_arr, np.float64)
    if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return math.nan
    return float(np.sum(a * b))


def _start_linearity_said(q: dict) -> str:
    """The words after a start-species reading that was read against the tangent's linearity residual."""
    lin = q.get("tangent_linearity")
    if not isinstance(lin, dict) or lin.get("gap_over_floor") is None:
        return ""
    return f" ({lin['gap_over_floor']:.2f} of the tangent's own linearity residual)"


def _squares_said(whole: list, sq_ok: bool) -> str:
    """What the adjoint-test line says after the squares pairs' worst reading: nothing when every gated pair passed,
    " (over the bar)" when one failed, else the pairs that could not be judged. THE BREAKAGE THIS PREVENTS: a pair
    whose two sides are both exactly 0 is graded NOT JUDGEABLE (_grade_pair) and makes the direction NOT JUDGEABLE,
    yet the line said "(over the bar)", which reads as a failed transpose."""
    if sq_ok:
        return ""
    if any(x.get("squares_verdict", V.PASS if x.get("squares_pass") else V.FAIL) == V.FAIL for x in whole):
        return " (over the bar)"
    names = []
    for x in whole:
        for prefix, pairs in (("", x.get("squares") or {}), ("end ", x.get("end_species") or {}),
                              ("start ", x.get("start_species") or {})):
            for key, q in pairs.items():
                if isinstance(q, dict) and q.get("verdict") == V.NOT_JUDGEABLE and prefix + key not in names:
                    names.append(prefix + key)
    return " (NOT JUDGEABLE" + (f": {', '.join(names)}" if names else "") + ")"


def _start_species_linearity(run, start_species: dict, start_over: dict, keys: list[str], scale: dict,
                             tl_cap: int) -> None:
    """Read each start-species pair that is over the bar against the tangent's own linearity residual on that pair,
    as the random pair is read (``RANDOM_PAIR_FLOORS``, ``LINEARITY_FACTOR``), and mark it consistent with the
    tangent's rounding when its gap is within that many residuals. Not under --proof (the caller skips it there).

    WHY THE PAIR NEEDS IT: a start-species pair ``<w, M v_s>`` against ``<M* w, v_s>`` takes the same random end
    weight ``w`` as the random pair, so ``<w, M v_s>`` is a sum of terms of both signs that cancel, and one rounding
    of the binary32 rules the window's tangent keeps (the scalar transport and its limiter, kept binary32 so they
    take the forward's branches, ``TANGENT_BINARY32_KERNELS``) is many roundings of that sum. At 120 km, two steps
    (x1.40962, GFS 2024-05-21 00Z, woof hex 0.7.4's door D120d) start snow read +9.41 roundings (bar 4) while every
    squares and end-species pair, whose weights are the tangent's own output and do not cancel, was inside the bar.
    The residual is measured, not assumed: the tangent of ``LINEARITY_FACTOR v_s`` over the factor against the
    tangent of ``v_s``, weighed as the random weight weighs it. A transpose fault larger than the tangent's rounding
    (a reverse missing a term, a wrong coefficient) still reads FAIL: an exactly linear tangent has a residual of
    binary64 rounding only, so its pairs keep the bar of 4 (tests/test_ad_gfs_v17_species_transpose.py)."""
    names = list(start_over)
    for b0 in range(0, len(names), max(1, int(tl_cap))):
        part = names[b0:b0 + max(1, int(tl_cap))]
        dirs = []
        for sname in part:
            idx, v_sl, _y, _gap = start_over[sname]
            vs = {k: np.zeros(np.asarray(_y[k]).shape if k != "scalars" else np.asarray(_y["scalars"]).shape,
                              np.float64) for k in keys}
            vs["scalars"][idx] = LINEARITY_FACTOR * np.asarray(v_sl, np.float64)
            dirs.append(_round_tl_direction(run, vs))
        outs = _call_tangent_many(run, dirs)
        del dirs
        for pos, sname in enumerate(part):
            idx, _v, y1, gap = start_over[sname]
            q = start_species[sname]
            y3 = outs[pos] if isinstance(outs, (list, tuple)) and pos < len(outs) else None
            if y3 is None or not _tree_matches_shapes(y3, y1, keys):
                q["tangent_linearity"] = {"factor": LINEARITY_FACTOR, "floor": None, "gap": _json_num(gap),
                                          "floor_roundings": None, "gap_over_floor": None,
                                          "allowed": RANDOM_PAIR_FLOORS, "consistent": False,
                                          "why": "missing or shape-mismatched tangent output"}
                continue
            floor = float(math.sqrt(sum(
                np.sum(((np.asarray(y3[k], np.float64) / LINEARITY_FACTOR - np.asarray(y1[k], np.float64))
                        * scale[k]) ** 2) for k in keys)))
            size = max(abs(q["lhs"] or 0.0), abs(q["rhs"] or 0.0), 1e-300)
            ratio = abs(gap) / floor if floor > 0.0 else math.inf
            ok = math.isfinite(floor) and math.isfinite(ratio) and ratio <= RANDOM_PAIR_FLOORS
            from .. import dot_bar as DB
            q["tangent_linearity"] = {"factor": LINEARITY_FACTOR, "floor": _json_num(floor), "gap": _json_num(gap),
                                      "floor_roundings": _json_num(floor / size / DB.EPS32),
                                      "gap_over_floor": _json_num(ratio), "allowed": RANDOM_PAIR_FLOORS,
                                      "consistent": bool(ok)}
            if ok:
                q["consistent_with_tangent_rounding"] = True
                q["pass"] = True
                q["verdict"] = V.PASS
        del outs


def whole_state_transpose(run, d: dict, w: dict, xN: dict, bar: float, proof: bool = False,
                          by_field: bool = True, redraw: bool = False, x0: dict | None = None) -> dict:
    """The transpose over the whole window state for one random direction ``d`` and random weight ``w``.

    THE SQUARES PAIRS, the judge: ``d`` is rounded once to the window's TL input dtype so both ``y = M d`` and
    ``<d, M* w>`` share the exact represented probe. For each non-scalar end field (rho, rho_theta, rho_u, rho_w)
    AND each scalar species slot (qv, qc, qr, qi, qs, qg, ni, nr, sgs_tke, o3mr), an independent sum-of-squares
    end seed ``w_s = (y_s * a_s) * a_s`` is graded at the door's bar in single-precision roundings (``end_species``).
    When a species' end-state RMS is zero (and finite) while its tangent slice is nonzero, ``a_s`` falls back to
    ``1 / rms(y_s)``; a zero-weight pair never passes. All reverse seeds (non-scalar fields, every end species,
    and the random seed ``w``) are batched through :meth:`Run.adjoint_many` so the window replays once.

    START-SPECIES PAIRS (``start_species``): reusing ``g = M* w`` from the independent whole-output random seed
    ``w`` in that same batch, each scalar species ``s`` forms a species-only start direction ``v_s = k_s P_s g``,
    rounded once to the TL input dtype, and compares ``<w, M v_s>`` against ``<g, v_s>`` via :meth:`Run.tangent_many`.

    THREE-WAY VERDICT: any measured contradiction (pair outside bar, non-finite value, or truncated/malformed
    output) yields ``FAIL``; otherwise any genuinely inactive/unjudgeable slot yields ``NOT JUDGEABLE`` (never
    silently passing and never falsely claiming a transpose failure); otherwise ``PASS``.
    """
    from .. import dot_bar as DB
    d_rep = _round_tl_direction(run, d)
    keys = [k for k in sorted(w) if k in d_rep]
    y_raw = run.tangent(d_rep)
    y = {k: np.asarray(y_raw[k], np.float64) for k in keys if k in y_raw}
    zero = lambda k: np.zeros(np.asarray(w[k]).shape, np.float64)

    # Overflow-safe finite end-state scales (NaN end-state RMS stays None, never falling into zero-scale fallback).
    xN_rms: dict[str, Any] = {}
    scale: dict[str, Any] = {}
    for k in keys:
        a = np.asarray(xN[k], np.float64)
        if a.ndim == 3:
            sp_rms = [_scaled_rms(a[i]) for i in range(a.shape[0])]
            xN_rms[k] = sp_rms
            scale[k] = np.array([[[0.0 if (r is None or r == 0.0) else (1.0 / r)]] for r in sp_rms], dtype=np.float64)
        else:
            r = _scaled_rms(a)
            xN_rms[k] = r
            scale[k] = 0.0 if (r is None or r == 0.0) else (1.0 / r)

    squares: dict[str, dict] = {}
    end_species: dict[str, dict] = {}
    start_species: dict[str, dict] = {}
    reverse_plan: list[tuple[str, Any, dict]] = []   # (kind, meta, frozen_seed)

    expect_scalars = ("scalars" in d_rep and "scalars" in w and np.asarray(w["scalars"]).ndim == 3
                      and np.asarray(w["scalars"]).shape[0] > 0)
    n_sp_expected = int(np.asarray(w["scalars"]).shape[0]) if expect_scalars else 0
    snames = _scalar_slot_names(run, n_sp_expected) if expect_scalars else ()
    scalars_y_ok = (expect_scalars and "scalars" in y
                    and y["scalars"].shape == np.asarray(w["scalars"]).shape)

    if by_field or proof:
        for key in keys:
            if key == "scalars" and expect_scalars:
                continue
            if key not in y or y[key].shape != np.asarray(w[key]).shape:
                squares[key] = {**_grade_pair(math.nan, math.nan, bar, [key], require_positive=True),
                                "status": "fail", "verdict": V.FAIL,
                                "why": f"missing or shape-mismatched tangent output for {key}"}
                continue
            if xN_rms[key] is None:
                squares[key] = {**_grade_pair(math.nan, math.nan, bar, [key], require_positive=True),
                                "status": "fail", "verdict": V.FAIL,
                                "why": f"non-finite end state on {key}"}
                continue
            yk = y[key]
            rms_y = _scaled_rms(yk)
            if rms_y is None:
                squares[key] = {**_grade_pair(math.nan, math.nan, bar, [key], require_positive=True),
                                "status": "fail", "verdict": V.FAIL,
                                "why": f"non-finite tangent output on {key}"}
                continue
            if rms_y == 0.0:
                squares[key] = {**_grade_pair(0.0, 0.0, bar, [key], require_positive=True),
                                "status": "not_judgeable", "verdict": V.NOT_JUDGEABLE,
                                "why": f"zero tangent output on {key}"}
                continue
            sk = (1.0 / xN_rms[key]) if xN_rms[key] > 0.0 else (1.0 / rms_y)
            w_slice = (yk * sk) * sk
            if not (np.all(np.isfinite(w_slice)) and np.any(w_slice)):
                squares[key] = {**_grade_pair(math.nan, math.nan, bar, [key], require_positive=True),
                                "status": "not_judgeable", "verdict": V.NOT_JUDGEABLE,
                                "why": f"non-representable squares seed on {key}"}
                continue
            reverse_plan.append(("field", key, np.array(w_slice, dtype=np.float64, copy=True)))

        if expect_scalars:
            if not scalars_y_ok:
                for idx, sname in enumerate(snames):
                    end_species[sname] = {
                        **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                        "index": idx, "species": sname, "status": "fail", "verdict": V.FAIL,
                        "why": "missing or malformed scalars tangent output",
                    }
            else:
                for idx, sname in enumerate(snames):
                    r_xN = xN_rms["scalars"][idx]
                    if r_xN is None:
                        end_species[sname] = {
                            **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                            "index": idx, "species": sname, "status": "fail", "verdict": V.FAIL,
                            "why": "non-finite end state on this species",
                        }
                        continue
                    ys = y["scalars"][idx]
                    rms_y = _scaled_rms(ys)
                    if rms_y is None:
                        end_species[sname] = {
                            **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                            "index": idx, "species": sname, "status": "fail", "verdict": V.FAIL,
                            "why": "non-finite tangent slice on this species",
                        }
                        continue
                    if rms_y == 0.0:
                        end_species[sname] = {
                            **_grade_pair(0.0, 0.0, bar, [f"scalars:{sname}"], require_positive=True),
                            "index": idx, "species": sname, "status": "not_judgeable", "verdict": V.NOT_JUDGEABLE,
                            "why": "zero tangent slice on this species",
                        }
                        continue
                    leg_s = (1.0 / r_xN) if r_xN > 0.0 else 0.0
                    used_s = leg_s if leg_s > 0.0 else (1.0 / rms_y)
                    w_slice = (ys * used_s) * used_s
                    if not (math.isfinite(used_s) and np.all(np.isfinite(w_slice)) and np.any(w_slice)):
                        end_species[sname] = {
                            **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                            "index": idx, "species": sname, "status": "not_judgeable", "verdict": V.NOT_JUDGEABLE,
                            "why": "non-representable end seed on this species",
                        }
                        continue
                    ratio = (leg_s / used_s) ** 2 if leg_s > 0.0 else 0.0
                    meta = {"index": idx, "species": sname, "scale_source": "xN" if leg_s > 0.0 else "y_fallback",
                            "legacy_weight_ratio": ratio}
                    reverse_plan.append(("end_species", meta, np.array(w_slice, dtype=np.float64, copy=True)))
    else:
        reached = [k for k in keys if k in y and np.any(y[k])]
        part = {}
        for k in reached:
            pk = float(np.sum((y[k] * scale[k]) ** 2))
            if pk > 0.0 and math.isfinite(pk):
                part[k] = pk
        if part:
            wq = {k: ((y[k] * scale[k]) * scale[k] / part[k] if k in part else zero(k)) for k in keys}
            reverse_plan.append(("pooled", list(part), _freeze_tree(wq)))
        else:
            squares["every end field"] = {
                **_grade_pair(0.0, 0.0, bar, reached, require_positive=True),
                "status": "not_judgeable", "verdict": V.NOT_JUDGEABLE,
                "why": "zero end-state scale on every reached field",
            }

    # Include the independent random seed w in the SAME reverse batch so the window replays once (chunked to
    # run.ad_batch_lanes when set so peak host RAM never exceeds admitted host memory).
    w_frozen = _freeze_tree(w)
    reverse_plan.append(("random", None, w_frozen))
    batch_cap = max(1, int(getattr(run, "ad_batch_lanes", None) or len(reverse_plan)))
    batch_malformed = False

    def _materialize_seed(kind: str, meta: Any, payload: Any) -> dict:
        if kind == "field":
            return {k: (payload.copy() if k == meta else zero(k)) for k in keys}
        if kind == "end_species":
            sd = {k: zero(k) for k in keys}
            sd["scalars"][meta["index"]] = payload.copy()
            return sd
        if kind == "pooled":
            return _freeze_tree(payload)
        return _freeze_tree(payload)

    g = None
    for b0 in range(0, len(reverse_plan), batch_cap):
        chunk = reverse_plan[b0 : b0 + batch_cap]
        chunk_seeds = [_materialize_seed(k_, m_, p_) for k_, m_, p_ in chunk]
        ad_results = _call_adjoint_many(run, chunk_seeds)
        del chunk_seeds
        if not isinstance(ad_results, (list, tuple)) or len(ad_results) != len(chunk):
            batch_malformed = True
        seq_res = list(ad_results) if isinstance(ad_results, (list, tuple)) else []
        for off, (kind, meta, payload) in enumerate(chunk):
            if off >= len(seq_res):
                if kind == "field":
                    squares[meta] = {**_grade_pair(math.nan, math.nan, bar, [meta], require_positive=True),
                                     "status": "fail", "verdict": V.FAIL, "why": "truncated adjoint_many output"}
                elif kind == "pooled":
                    squares["every end field"] = {**_grade_pair(math.nan, math.nan, bar, meta, require_positive=True),
                                                  "status": "fail", "verdict": V.FAIL, "why": "truncated adjoint_many output"}
                elif kind == "end_species":
                    sname = meta["species"]
                    end_species[sname] = {
                        **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                        "index": meta["index"], "species": sname, "status": "fail", "verdict": V.FAIL,
                        "why": "truncated adjoint_many output",
                    }
                continue
            gout = seq_res[off]
            if kind == "random":
                g = gout if _tree_matches_shapes(gout, d_rep, keys) else None
                if g is None:
                    batch_malformed = True
                continue
            if not _tree_matches_shapes(gout, d_rep, keys):
                if kind == "field":
                    squares[meta] = {**_grade_pair(math.nan, math.nan, bar, [meta], require_positive=True),
                                     "status": "fail", "verdict": V.FAIL,
                                     "why": "missing or shape-mismatched adjoint output"}
                elif kind == "pooled":
                    squares["every end field"] = {**_grade_pair(math.nan, math.nan, bar, meta, require_positive=True),
                                                  "status": "fail", "verdict": V.FAIL,
                                                  "why": "missing or shape-mismatched adjoint output"}
                elif kind == "end_species":
                    sname = meta["species"]
                    end_species[sname] = {
                        **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                        "index": meta["index"], "species": sname, "status": "fail", "verdict": V.FAIL,
                        "why": "missing or shape-mismatched adjoint output",
                    }
                continue
            if kind == "field":
                lq = _slot_dot(y[meta], payload)
                rq = _safe_vdot(d_rep, gout, keys)
                squares[meta] = {**_grade_pair(lq, rq, bar, [meta], require_positive=True), "status": "checked"}
            elif kind == "pooled":
                lq = _safe_vdot(y, payload, keys)
                rq = _safe_vdot(d_rep, gout, keys)
                squares["every end field"] = {**_grade_pair(lq, rq, bar, meta, require_positive=True), "status": "checked"}
            elif kind == "end_species":
                sname = meta["species"]
                sidx = meta["index"]
                lq = _slot_dot(y["scalars"][sidx], payload)
                rq = _safe_vdot(d_rep, gout, keys)
                end_species[sname] = {
                    **_grade_pair(lq, rq, bar, [f"scalars:{sname}"], require_positive=True),
                    "index": sidx, "species": sname, "status": "checked",
                    "scale_source": meta["scale_source"], "legacy_weight_ratio": meta["legacy_weight_ratio"],
                }
        del ad_results, seq_res

    # Reconstruct legacy squares["scalars"] independently from component dots with legacy weights (diagnostic only;
    # gating rests on the independent end_species and start_species pairs, never letting a pooled pass hide a fault
    # or an all-fallback 0==0 claim pass).
    if (by_field or proof) and expect_scalars:
        checked_end = [q for q in end_species.values() if q.get("status") == "checked"
                       and q["lhs"] is not None and q["rhs"] is not None]
        lq_leg = float(sum(q["lhs"] * q.get("legacy_weight_ratio", 0.0) for q in checked_end))
        rq_leg = float(sum(q["rhs"] * q.get("legacy_weight_ratio", 0.0) for q in checked_end))
        if lq_leg > 0.0:
            leg_doc = _grade_pair(lq_leg, rq_leg, bar, ["scalars"], require_positive=True)
            leg_doc["status"] = "reconstructed_diagnostic"
            leg_doc["reconstructed_from_species"] = True
        else:
            leg_doc = _grade_pair(0.0, 0.0, bar, ["scalars"], require_positive=True)
            leg_doc["status"] = "not_judgeable"
            leg_doc["reconstructed_from_species"] = True
            leg_doc["why"] = "legacy end-state RMS is zero on every scalar species (graded via end_species fallback)"
        squares["scalars"] = leg_doc

    # Start-species pairs: reuse g = M* w from the batch above; one species-only TL per species via tangent_many.
    if (by_field or proof) and expect_scalars:
        if g is None or "scalars" not in g or np.asarray(g["scalars"]).shape != np.asarray(d_rep["scalars"]).shape:
            for idx, sname in enumerate(snames):
                start_species[sname] = {
                    **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                    "index": idx, "species": sname, "status": "fail", "verdict": V.FAIL,
                    "why": "missing or malformed scalars adjoint output",
                }
        else:
            g_sc = np.asarray(g["scalars"], np.float64)
            x0_ref = x0 if x0 is not None else getattr(run, "x0", None)
            x0_sc = np.asarray(x0_ref["scalars"], np.float64) if (x0_ref is not None and "scalars" in x0_ref) else None
            tl_dt = _tl_input_dtype(run)
            start_plan: list[tuple[int, str, np.ndarray]] = []
            start_over: dict[str, tuple] = {}
            for idx, sname in enumerate(snames):
                gi = g_sc[idx]
                g_rms = _scaled_rms(gi)
                if g_rms is None:
                    start_species[sname] = {
                        **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                        "index": idx, "species": sname, "status": "fail", "verdict": V.FAIL,
                        "why": "non-finite projected start gradient on this species",
                    }
                    continue
                if g_rms == 0.0:
                    start_species[sname] = {
                        **_grade_pair(0.0, 0.0, bar, [f"scalars:{sname}"], require_positive=True),
                        "index": idx, "species": sname, "status": "not_judgeable", "verdict": V.NOT_JUDGEABLE,
                        "why": "zero projected start gradient on this species",
                    }
                    continue
                x0_r = (_scaled_rms(x0_sc[idx])
                        if (x0_sc is not None and x0_sc.ndim == 3 and idx < x0_sc.shape[0]) else 0.0)
                base_scale = x0_r if (x0_r is not None and x0_r > 0.0) else 1.0
                v_unit = gi / g_rms
                v_slice = np.asarray(v_unit * (1e-3 * base_scale), tl_dt).astype(np.float64, copy=True)
                rp_check = _slot_dot(gi, v_slice)
                if not (math.isfinite(rp_check) and rp_check > 0.0):
                    start_species[sname] = {
                        **_grade_pair(0.0, 0.0, bar, [f"scalars:{sname}"], require_positive=True),
                        "index": idx, "species": sname, "status": "not_judgeable", "verdict": V.NOT_JUDGEABLE,
                        "why": "start-species probe rounded away in TL input precision",
                    }
                    continue
                start_plan.append((idx, sname, v_slice))
            if start_plan:
                tl_cap = max(1, int(getattr(run, "ad_batch_lanes", None) or len(start_plan)))
                for b0 in range(0, len(start_plan), tl_cap):
                    chunk = start_plan[b0 : b0 + tl_cap]
                    chunk_dirs = []
                    for idx_, _sn, v_sl in chunk:
                        vs = {k: np.zeros(np.asarray(d_rep[k]).shape, np.float64) for k in d_rep}
                        vs["scalars"][idx_] = v_sl.copy()
                        chunk_dirs.append(vs)
                    tl_outs = _call_tangent_many(run, chunk_dirs)
                    del chunk_dirs
                    if not isinstance(tl_outs, (list, tuple)) or len(tl_outs) != len(chunk):
                        batch_malformed = True
                    seq_tl = list(tl_outs) if isinstance(tl_outs, (list, tuple)) else []
                    for pos, (idx, sname, v_sl) in enumerate(chunk):
                        if pos >= len(seq_tl) or not _tree_matches_shapes(seq_tl[pos], w_frozen, keys):
                            start_species[sname] = {
                                **_grade_pair(math.nan, math.nan, bar, [f"scalars:{sname}"], require_positive=True),
                                "index": idx, "species": sname, "status": "fail", "verdict": V.FAIL,
                                "why": ("truncated tangent_many output" if pos >= len(seq_tl)
                                        else "missing or shape-mismatched tangent output"),
                            }
                            continue
                        lp = _safe_vdot(w_frozen, seq_tl[pos], keys)
                        rp = _slot_dot(g_sc[idx], v_sl)
                        start_species[sname] = {
                            **_grade_pair(lp, rp, bar, [f"scalars:{sname}"], require_positive=True),
                            "index": idx, "species": sname, "status": "checked",
                        }
                        if (not proof and start_species[sname]["verdict"] == V.FAIL
                                and math.isfinite(lp) and math.isfinite(rp)):
                            start_over[sname] = (idx, v_sl, seq_tl[pos], lp - rp)
                    del tl_outs, seq_tl
                if start_over:
                    _start_species_linearity(run, start_species, start_over, keys, scale, tl_cap)

    lhs = _safe_vdot(y, w_frozen, keys) if _tree_matches_shapes(y, w_frozen, keys) else math.nan
    rhs = _safe_vdot(d_rep, g, keys) if g is not None else math.nan
    reading = _safe_roundings(lhs, rhs)
    exact = reading is not None and abs(reading) <= bar * (1.0 + 1e-12)

    # Gate on independent non-scalar squares + end_species + start_species (three-way: FAIL > NOT JUDGEABLE > PASS).
    gated_docs: list[dict] = []
    if by_field or proof:
        gated_docs.extend(q for k, q in squares.items() if k != "scalars")
        if expect_scalars:
            gated_docs.extend(end_species.values())
            gated_docs.extend(start_species.values())
    else:
        gated_docs.extend(squares.values())

    gated_verdicts = [q.get("verdict", V.PASS if q.get("pass") else V.FAIL) for q in gated_docs]
    if batch_malformed or V.FAIL in gated_verdicts:
        squares_verdict = V.FAIL
    elif not gated_docs or V.NOT_JUDGEABLE in gated_verdicts:
        squares_verdict = V.NOT_JUDGEABLE
    else:
        squares_verdict = V.PASS

    end_species_pass = (not (by_field or proof) or not expect_scalars
                        or (bool(end_species) and all(q["pass"] for q in end_species.values())))
    start_species_pass = (not (by_field or proof) or not expect_scalars
                          or (bool(start_species) and all(q["pass"] for q in start_species.values())))
    squares_pass = (squares_verdict == V.PASS)

    out = {"lhs": _json_num(lhs), "rhs": _json_num(rhs),
           "rel": _json_num(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)) if (math.isfinite(lhs) and math.isfinite(rhs)) else None,
           "roundings": _json_num(reading),
           "exact": exact, "squares": squares, "end_species": end_species, "start_species": start_species,
           "end_species_pass": end_species_pass, "start_species_pass": start_species_pass,
           "squares_pass": squares_pass, "squares_verdict": squares_verdict,
           "tangent_linearity": None, "redraw": None}
    consistent = False
    y3 = None
    redraw_malformed = False
    if redraw and reading is not None:
        f = float(LINEARITY_FACTOR)      # one resized tangent serves the second reading and the linearity residual
        if f != float(DB.REDRAW_FACTOR):
            raise GfsV17DoorError("adjoint-test --suite gfs_v17: --dot-redraw: the redraw factor and the linearity "
                                  "factor differ; the second reading would need a tangent of its own")
        d3 = _round_tl_direction(run, {k: f * np.asarray(v, np.float64) for k, v in d_rep.items()})
        w3 = {k: f * np.asarray(v, np.float64) for k, v in w_frozen.items()}
        y3 = run.tangent(d3)
        g3 = run.adjoint(w3)
        if not (_tree_matches_shapes(y3, w3, keys) and _tree_matches_shapes(g3, d3, keys)):
            redraw_malformed = True
            l3, r3 = math.nan, math.nan
        else:
            l3, r3 = _safe_vdot(y3, w3, keys), _safe_vdot(d3, g3, keys)
            if not (math.isfinite(l3) and math.isfinite(r3)):
                redraw_malformed = True
        r3_rd = _safe_roundings(l3, r3)
        if r3_rd is None:
            redraw_malformed = True
        r3_den = max(abs(l3), abs(r3)) if (math.isfinite(l3) and math.isfinite(r3)) else 0.0
        out["redraw"] = {"factor": f, "lhs": _json_num(l3), "rhs": _json_num(r3),
                         "rel": _json_num(abs(l3 - r3) / r3_den) if r3_den > 0.0 else None,
                         "roundings": r3_rd}
    if not exact and not proof and reading is not None:
        if y3 is None:
            y3 = run.tangent(_round_tl_direction(run, {k: LINEARITY_FACTOR * np.asarray(v, np.float64)
                                                       for k, v in d_rep.items()}))
        if not _tree_matches_shapes(y3, y, keys):
            redraw_malformed = True
            consistent = False
        else:
            floor = float(math.sqrt(sum(np.sum(((np.asarray(y3[k], np.float64) / LINEARITY_FACTOR - y[k]) * scale[k]) ** 2)
                                        for k in keys)))
            size = max(abs(lhs), abs(rhs), 1e-300)
            ratio = abs(lhs - rhs) / floor if floor > 0.0 else math.inf
            consistent = math.isfinite(floor) and ratio <= RANDOM_PAIR_FLOORS
            out["tangent_linearity"] = {"factor": LINEARITY_FACTOR, "floor": _json_num(floor),
                                        "gap": _json_num(lhs - rhs),
                                        "floor_roundings": _json_num(floor / size / DB.EPS32),
                                        "gap_over_floor": _json_num(ratio),
                                        "allowed": RANDOM_PAIR_FLOORS, "consistent": consistent}
    out["consistent_with_tangent_rounding"] = consistent
    # Three-way verdict for the direction: random-pair failure or malformed redraw always FAILS; else squares_verdict decides.
    random_ok = exact or consistent
    if redraw_malformed or not random_ok or squares_verdict == V.FAIL:
        out["verdict"] = V.FAIL
    elif squares_verdict == V.NOT_JUDGEABLE:
        out["verdict"] = V.NOT_JUDGEABLE
    else:
        out["verdict"] = V.PASS
    out["pass"] = (out["verdict"] == V.PASS)
    return out


def region_weights(run: Run, args, door: str) -> tuple[np.ndarray, str, list[int]]:
    from .. import ad_doors as D
    at = D.resolve_at(getattr(args, "at", None), run.geometry)
    box, circle = getattr(args, "box", None), getattr(args, "circle", None)
    if door == "adjoint-test" and not box and not circle:
        la, lo = at.split(",")
        circle = f"{la},{lo},{1.25 * float(getattr(args, 'radius_km', None) or 1200.0)}"
    cells, where = D.select_cells(run.geometry, box, circle)
    w = np.zeros(run.cells)
    w[cells] = np.asarray(run.geometry["areaCell"], np.float64)[cells]
    levels = D.parse_levels(getattr(args, "levels", None), run.levels)
    return w, where, levels


def direction_bump(run: Run, args) -> tuple[dict, dict]:
    from .. import ad_doors as D
    at = D.resolve_at(getattr(args, "at", None), run.geometry)
    amp = float(getattr(args, "amplitude", None) or 1.0)
    rad = float(getattr(args, "radius_km", None) or 1200.0)
    width = float(getattr(args, "level_width", None) or 4.0)
    level = int(getattr(args, "level", None) or 32)
    level = min(level, run.levels)
    th = bump(run.geometry, run.levels, at, level, amp, rad, width)
    d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in run.x0.items()}
    d["rho_theta"] = np.asarray(run.x0["rho"], np.float64) * th
    return d, {"at": at, "level": level, "amplitude_K": amp, "radius_km": rad, "level_width": width,
               "field": "theta_m (rho held)"}


# ----------------------------------------------------------------------------------------------------- doors
STRICT_ENV = "GPUWM_NUMERICS"            # the engine's
HEX_STRICT_ENV = "WOOF_HEX_NUMERICS"    # hex's: its command line sets the engine's from it
REEXEC_ENV = "WOOF_HEX_GFS_V17_RESTARTED"


def strict_process(door: str) -> None:
    """The window's GFS physics twins are of the binary64 strict forward, which the engine builds only in a process
    started in strict mode (GPUWM_NUMERICS=strict before woof loads): the door starts itself again so, saying so.
    THE BREAKAGE THIS PREVENTS: a plain shell ran the window in fast mode and SAMF's strict build refused at the
    window's first step, after the dycore was built (a minute of card time for a refusal)."""
    if os.environ.get(STRICT_ENV) == "strict" and os.environ.get(HEX_STRICT_ENV) == "strict":
        return
    if os.environ.get(REEXEC_ENV):
        # hex's --numerics (or WOOF_HEX_NUMERICS) chose fast after the restart: refused, not restarted again
        raise GfsV17DoorError(f"{door} --suite gfs_v17: the window needs strict numerics and this command chose fast "
                              "(--numerics fast or WOOF_HEX_NUMERICS=fast); drop it. Nothing ran on a card")
    import sys
    print(f"woof hex {door}: gfs_v17: the window runs the GFS physics in strict (binary64) numerics; starting again "
          f"with {HEX_STRICT_ENV}=strict and {STRICT_ENV}=strict", flush=True)
    env = dict(os.environ, **{STRICT_ENV: "strict", HEX_STRICT_ENV: "strict", REEXEC_ENV: "1"})
    argv = list(getattr(sys, "orig_argv", None) or [sys.executable] + sys.argv)
    os.execve(sys.executable, [sys.executable] + argv[1:], env)


def refuse_uncovered(door: str) -> None:
    """Refuse, naming each piece, when the installed engine's gfs_v17 step lacks a twin or has one on a stale forward
    pin (the reason the row table gives). THE BREAKAGE THIS PREVENTS: the window ran a step with a piece missing
    from its derivative, or a twin of a forward that has since changed, and printed a gradient of another model."""
    from . import rows as R
    why = R.no_derivative_reason(SUITE)
    if why:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: no derivative: {why}. Nothing ran on a card")


#: Doors that run the window's reverse (adjoint) pass. The tangent door runs only the forward and tangent passes.
REVERSE_DOORS = ("adjoint-test", "sensitivity", "param-grad")


def refuse_missing_samf_nvcc(door: str) -> None:
    """THE BREAKAGE THIS PREVENTS: the fast SAMF tangent and reverse compile with nvcc. Without the
    compiler, a window built and ran the forward before the first derivative failed to launch nvcc."""
    if not fast_ad_on():
        return
    try:
        from woof.ad.samf_nvcc import require_samf_nvcc
    except ModuleNotFoundError as error:
        # Older engines use PATH or the conventional toolkit location and cannot discover the wheel.
        if error.name != "woof.ad.samf_nvcc":
            raise
        import shutil
        if shutil.which("nvcc") or shutil.which("/usr/local/cuda/bin/nvcc"):
            return
        raise GfsV17DoorError(f"{door} --suite gfs_v17: {FAST_AD_ENV}=1 needs nvcc for the fast SAMF "
                              "derivative. Put the CUDA toolkit's nvcc on PATH. Nothing ran on a card") from None
    try:
        require_samf_nvcc()
    except RuntimeError as error:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: {error} Nothing ran on a card") from None


def refuse_fast_reverse(door: str, env=None) -> None:
    """Refuse, by name, the fast adjoint's reverse pass (WOOF_GFS_V17_ANALYTICAL_AD=1, experimental).
    THE BREAKAGE THIS PREVENTS: its gradient is not the exact transpose of its tangent. 120 km, 2 steps, rented
    96 GB card, 3 Dec 2026: the whole-state transpose check failed with a relative gap of 1.00 (leg h2b), and the
    dot test read 172 roundings against a bar of 4. A user would get sensitivities that do not match the model.
    Its tangent passed its checks (120 km and 60 km), so the tangent door stays open, and adjoint-test runs (0.7.3: it
    hands out no gradient, and it is the check that measures a fix). Remove this refusal when a fix passes the 120 km
    whole-state transpose check."""
    if door == "adjoint-test" and fast_ad_on(env):
        # 0.7.3: adjoint-test hands out no gradient, only its verdict (dot test, whole-state transpose, Taylor and
        # zero tests; exit non-zero on FAIL), so it is the door that measures a fix to the fast reverse and it runs.
        print(f"woof hex adjoint-test: {FAST_AD_ENV}=1: the fast adjoint was last measured not the exact transpose "
              "of its tangent (120 km, 2 steps, 3 Dec 2026: relative gap 1.00, dot 172 roundings against a bar of 4); "
              "this run judges it", flush=True)
        return
    if door in REVERSE_DOORS and fast_ad_on(env):
        raise GfsV17DoorError(
            f"{door} --suite gfs_v17 with {FAST_AD_ENV}=1 (the fast adjoint, experimental): refused. Its reverse pass "
            "is not yet the exact transpose of its tangent: at 120 km, 2 steps, the whole-state transpose check "
            "failed (relative gap 1.00). Unset " + FAST_AD_ENV + " to use the default adjoint, which this door "
            "checks and supports. The fast tangent (woof hex tangent) stays available. Nothing ran on a card")


#: The engine's stabilisation preset setting --ad-preset writes (woof.ad.gfs_v17.stabilize.STAB_PRESETS).
PRESET_ENV = "WOOF_AD_STAB_PRESET"
DAMPED_ENV = "WOOF_AD_STABILIZE"
#: set beside DAMPED_ENV when :func:`set_window_rule` chose it, so a later window in the same process chooses again.  A mark the
#: door leaves for itself, not an option: its name keeps it out of the hill-climb's catalogue of GPUWM_* words
DAMPED_BY_DOOR_ENV = "WOOF_HEX_DAMPED_BY_DOOR"

#: The longest window (hours) whose exact reverse was shown to answer a 1 K edit: radiation is called once in it.  2, 3 and 5 steps at 120 km, 19 Dec 2026.
EXACT_WINDOW_H = 1.0


class WindowRun(NamedTuple):
    """A gradient window that was run: ``door``, the mesh's ``cells``, the ``metrics`` (None: any), the window's ``hours``, the columns
    of a physics ``chunk``, the least card memory it was run in (``card_mib``) and the run in ``words``.  Each ran with host offload."""
    door: str
    cells: int
    metrics: tuple | None
    hours: float
    chunk: int
    card_mib: int
    words: str


def _windows_run() -> tuple[WindowRun, ...]:
    """data/gfs-v17-gradient-windows.v1.json: the gradient windows the commands and `investigate` offer, the one list that the refusals and the
    guide's table read too.  A longer window, another mesh, quantity or card size is one more row there, with its run.
    THE BREAKAGE THIS PREVENTS (20 Dec 2026): one limit in hours for every card offered a 24 GB card and a 48 GB card a 3 h window that
    only a 32 GB card had run, each by another route."""
    doc = json.loads((Path(__file__).resolve().parents[1] / "data" / "gfs-v17-gradient-windows.v1.json").read_text(encoding="utf-8"))
    return tuple(WindowRun(r["door"], r["cells"], tuple(r["metrics"]) if r["metrics"] else None, r["steps"] * r["dt_s"] / 3600.0,
                           r["chunk_cols"], r["card_free_mib"], r["run"]) for r in doc["runs"])


WINDOWS_RUN = _windows_run()
#: The card those windows ran on.  A larger one runs them as it did: the same share of the tape on the card (RUN_CARD_MIB) and each large
#: tape given back once read (KEEP_TAPES_ENV).
RUN_CARD_MIB = 32_149
KEEP_TAPES_ENV = "WOOF_GFS_V17_KEEP_AD_GPU"


def windows_run(door: str, *, cells: int | None = None, card_mib: int | None = None, metric: str | None = None,
                chunk: int | None = None, offload: bool = True) -> list[WindowRun]:
    """The rows of WINDOWS_RUN for these facts.  A fact left out (None) is not asked."""
    return [r for r in WINDOWS_RUN if r.door == door and offload and cells in (None, r.cells) and chunk in (None, r.chunk)
            and (card_mib is None or card_mib >= r.card_mib) and (metric is None or r.metrics is None or metric in r.metrics)]


def window_run(door: str, hours: float, **facts) -> WindowRun | None:
    """The first row a window of ``hours`` is inside, with :func:`windows_run`'s facts, or None."""
    return next((r for r in windows_run(door, **facts) if hours <= r.hours + 1e-9), None)


def longest_run(door: str, **facts) -> WindowRun | None:
    """The row with the longest window, with :func:`windows_run`'s facts."""
    return max(windows_run(door, **facts), key=lambda r: r.hours, default=None)


#: (hours, run) of the longest window of each gradient door, on any mesh, card and quantity
LONGEST_SHOWN = {door: (getattr(longest_run(door), "hours", 0.0), getattr(longest_run(door), "words", "none"))
                 for door in ("sensitivity", "param-grad")}


def longest_said(door: str, *, cells: int | None = None, card_mib: int | None = None, metric: str | None = None,
                 chunk: int | None = None, offload: bool = True) -> str:
    facts = {"cells": cells, "card_mib": card_mib, "metric": metric, "chunk": chunk, "offload": offload}
    row = longest_run(door, **facts)
    here = "".join(w for w in (f" for {metric}" if metric else "", f" on {cells:,} cells" if cells else "",
                               f" in {card_mib:,} MiB of card memory" if card_mib is not None else "",
                               f" in chunks of {chunk:,} columns" if chunk else "",
                               "" if offload else f" with the step's tape on the card ({OFFLOAD_ENV}=0)") if w)
    said = f"the longest shown{here} is {row.hours:g} h ({row.words})" if row else f"no window was shown{here}"
    other = longest_run(door, metric=metric)
    if other and (row is None or other.hours > row.hours + 1e-9):
        said += f"; the longest{f' for {metric}' if metric else ''} is {other.hours:g} h ({other.words}), in {other.card_mib:,} MiB"
    return said


#: what the damped reverse leaves out of a gradient, for the receipt, the file and the guide
DAMPED_LEAVES_OUT = ("what a change of cloud, ice or snow particle size does to the radiation (held)",
                     "part of the steepest response of the microphysics, the convection and the boundary layer (held or damped)")


def window_damped(window_h: float) -> bool:
    """Whether a gradient's window takes the damped reverse when nobody says: longer than EXACT_WINDOW_H, radiation is called again
    inside it.  THE BREAKAGE THIS PREVENTS (120 km, 15 steps, 19 Dec 2026): the exact reverse divides by the ice of cells that
    have almost none each time radiation is called, and the forward gave a 1 K edit 0.003 of what that gradient predicted."""
    return window_h > EXACT_WINDOW_H + 1e-9


def window_reverse(door: str, window_h: float, env=None, *, cells: int | None = None, card_mib: int | None = None,
                   metric: str | None = None, chunk: int | None = None) -> dict:
    """What ``door`` (sensitivity or param-grad) does with a window of ``window_h`` hours, asked before anything runs; changes
    nothing: {"reverse": "exact", "damped" or "refused", "by": "length" or "user", "fields": the only fields it can give, or None
    for every field (each then judged by the check), "why"}.  Exact up to EXACT_WINDOW_H, damped past it, refused
    where no run covers it (WINDOWS_RUN); WOOF_AD_STABILIZE (1 or 0) or a preset is the user's own choice, kept at any length.  Give
    the mesh's ``cells``, the card memory free for it (``card_mib``) and the ``metric``: what is left out is not asked."""
    env = os.environ if env is None else env
    word = "" if env.get(DAMPED_BY_DOOR_ENV) else str(env.get(DAMPED_ENV) or "").strip().lower()
    preset = str(env.get(PRESET_ENV) or "").strip()
    only = ("dJ_dtheta_m",) if door == "sensitivity" else None
    if word or preset:
        damped = word not in ("0", "false", "no", "off")
        return {"reverse": "damped" if damped else "exact", "by": "user", "fields": only if damped else None,
                "why": f"{DAMPED_ENV}={word}" if word else f"{PRESET_ENV}={preset}"}
    facts = {"cells": cells, "card_mib": card_mib, "metric": metric, "chunk": chunk, "offload": env.get(OFFLOAD_ENV) != "0"}
    if door in LONGEST_SHOWN and window_run(door, window_h, **facts) is None:
        return {"reverse": "refused", "by": "length", "fields": (), "why": longest_said(door, **facts)}
    if door in LONGEST_SHOWN and window_damped(window_h):
        return {"reverse": "damped", "by": "length", "fields": only,
                "why": f"a window longer than {EXACT_WINDOW_H:g} h calls radiation more than once"}
    return {"reverse": "exact", "by": "length", "fields": None, "why": f"a window of {EXACT_WINDOW_H:g} h or less"}


def set_window_rule(door: str, steps: int, dt: float, env=None, **facts) -> dict | None:
    """:func:`window_reverse`'s answer set for the engine before the window is priced, or its refusal.  THE BREAKAGE THIS PREVENTS:
    a window of 3 h took 29 minutes of a card for a gradient its check then refused (19 Dec 2026)."""
    env = os.environ if env is None else env
    if env.pop(DAMPED_BY_DOOR_ENV, None):
        env.pop(DAMPED_ENV, None)
    hours = steps * dt / 3600.0
    rule = window_reverse(door, hours, env, **facts)
    if rule["reverse"] == "refused":
        row = longest_run(door, offload=env.get(OFFLOAD_ENV) != "0", **facts)
        most = int(row.hours * 3600.0 / dt + 1e-9) if row else 0
        raise GfsV17DoorError(f"{door} --suite gfs_v17: a window of {hours:g} h ({steps} steps of {dt:g} s) is refused: "
                              f"{rule['why']}. {f'Ask for --steps {most} or fewer, or set' if most else 'Set'} "
                              f"{DAMPED_ENV}=1 to run it all the same and let its check say. Nothing ran on a card")
    if rule["by"] == "user" or rule["reverse"] == "exact":
        return None
    env[DAMPED_ENV] = env[DAMPED_BY_DOOR_ENV] = "1"
    print(f"woof hex {door}: gfs_v17: a window of {hours:g} h calls radiation more than once, so it takes the damped reverse. It "
          f"leaves out {'; '.join(DAMPED_LEAVES_OUT)}. {DAMPED_ENV}=0 takes the exact one", flush=True)
    return {"damped": True, "chosen_by": f"a window longer than {EXACT_WINDOW_H:g} h"}


def not_run_words(run) -> str | None:
    """What a window's receipt and output say beside its check's verdict when no window like it was run, or it was run with the other
    reverse; None for one inside WINDOWS_RUN.  A user's WOOF_AD_STABILIZE reaches such a window, and so does a caller of Run in Python."""
    hours = run.steps * run.dt / 3600.0
    facts = {"cells": run.cells, "metric": getattr(run.args, "metric", None) or "theta_m", "chunk": run.chunk, "offload": run.offload,
             "card_mib": run.price.get("card_free_mib")}
    row = window_run(run.door, hours, **facts)
    if row is None:
        return f"no window like this one was run before ({longest_said(run.door, **facts)})"
    if stabilised(run) != window_damped(hours):
        return f"its run took the {'damped' if window_damped(hours) else 'exact'} reverse, this one the other ({row.words})"
    return None


def default_steps(door: str, dt: float, env=None, **facts) -> int:
    """The window's steps when --steps is not given: DEFAULT_STEPS, or as many as were run here when that is fewer."""
    row = None if window_reverse(door, 0.0, env, **facts)["by"] == "user" else longest_run(door, **facts)
    return max(1, min(DEFAULT_STEPS[door], int(row.hours * 3600.0 / dt + 1e-9))) if row else DEFAULT_STEPS[door]


def _engine_version() -> str:
    try:
        from importlib.metadata import version
        return "woof " + version("recast-woof")
    except Exception:
        return "woof, version unknown"


#: --ad-preset words and the engine preset each runs (WOOF_AD_STAB_PRESET).  ``damped`` is the held and damped model
#: that 0.7.13 called ``6h``: it has been run over 2 steps (24 minutes at 120 km, 12 at 60 km), not six hours
#: (docs/gfs-v17-sensitivity.md), so the name says what it does; ``6h`` is still read, and says so.
AD_PRESETS = {"damped": "6h", "6h": "6h"}


def apply_ad_preset(args: argparse.Namespace, door: str, env=None) -> str | None:
    """--ad-preset NAME (experimental, off by default): the engine's named stabilisation preset, written to
    WOOF_AD_STAB_PRESET before the restart so every twin of the window builds its policy from it; the name, or None
    without the word (nothing is written then).  THE BREAKAGE THIS PREVENTS: a preset or WOOF_AD_STABILIZE=0 already
    in the environment would run another setting under a receipt naming this one, and an engine without the preset
    would fail after the window was built; each is refused by name before any card."""
    word = getattr(args, "ad_preset", None)
    if not word:
        return None
    name = AD_PRESETS.get(word, word)   # the engine's name of the preset
    target = os.environ if env is None else env
    try:
        from woof.ad.gfs_v17.stabilize import STAB_PRESETS
    except ImportError:
        STAB_PRESETS = {}
    if name not in STAB_PRESETS or name == "default":
        raise GfsV17DoorError(f"{door} --suite gfs_v17 --ad-preset {name}: the installed woof ({_engine_version()}) "
                              f"has no stabilisation preset {name} (WOOF_AD_STAB_PRESET); the preset is the engine's "
                              "half of this option. Nothing ran on a card")
    have = str(target.get(PRESET_ENV) or "").strip()
    if have and have != name:
        raise GfsV17DoorError(f"{door} --suite gfs_v17 --ad-preset {name}: the environment sets {PRESET_ENV}={have}; "
                              "unset it or drop --ad-preset. Nothing ran on a card")
    if str(target.get("WOOF_AD_STABILIZE") or "").strip().lower() in ("0", "false", "no", "off"):
        raise GfsV17DoorError(f"{door} --suite gfs_v17 --ad-preset {name}: WOOF_AD_STABILIZE turns the "
                              "stabilisation off and the preset needs it on; unset it. Nothing ran on a card")
    if not target.get(REEXEC_ENV):
        print(f"woof hex {door}: gfs_v17: stabilisation preset {word} (experimental, off by default): the derivative "
              "is of the held and damped model, not the exact one; it has been run over 2 steps, not shown over hours"
              + ("; 6h is the older name of --ad-preset damped" if word == "6h" else ""), flush=True)
    target[PRESET_ENV] = name
    return word


def run(door: str, args: argparse.Namespace) -> int:
    if door not in DOORS:
        raise GfsV17DoorError(f"{door}: no gfs_v17 window door")
    refuse_words(args, door)   # a wrong word is refused before the process restarts
    apply_ad_preset(args, door)   # before the restart, which carries the environment
    refuse_missing_samf_nvcc(door)
    refuse_fast_reverse(door)  # before the restart, so nothing is built or compiled for a refused run
    strict_process(door)
    refuse_uncovered(door)
    args.window_rule = True
    r = Run(args, door)
    r.build()
    return {"tangent": _tangent, "adjoint-test": _adjoint_test, "sensitivity": _sensitivity,
            "param-grad": _param_grad}[door](r, args)


def _jfun(name, w, levels, column=None):
    return lambda x: metric_value(x, name, w, levels, column)


def _levels_meta(name: str, levels: list[int]):
    return "the whole column" if name in COLUMN_METRICS else [k + 1 for k in levels]


def _adjoint_test(r: Run, args) -> int:
    b = bars()
    metric = getattr(args, "metric", None) or "theta_m"
    w, where, levels = region_weights(r, args, "adjoint-test")
    d, dmeta = direction_bump(r, args)
    d_in = _round_tl_direction(r, d)
    # under the stabilisation (WOOF_AD_STABILIZE=1) the gradient is the derivative of the held and damped model: the
    # exact tangent of the same window along the same direction says what the stabilisation changes (its slope over
    # the stabilised one), and that sets the band the Taylor part is judged in (V.stabilised_band). THE BREAKAGE THIS
    # PREVENTS: the stabilised check printed FAIL, exit 3, for the behaviour the stabilisation is (240 km, 1 step: a
    # steady 0.954 to 0.968 at all 9 sizes), and its line did not say the stabilisation was on.
    stab = stabilised(r)
    exact_tl = r.exact_tangent(d_in) if stab else None
    xN = r.forward()
    jf = _jfun(metric, w, levels, r.column)
    j0 = jf(xN)
    seed = metric_seed(xN, metric, w, levels, r.column)
    tl = r.tangent(d_in)
    g = r.adjoint(seed)
    lhs, rhs = vdot(tl, seed), vdot(d_in, g)
    dot_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
    band = V.stabilised_band(vdot(exact_tl, seed), rhs, b["taylor_best_err"]) if stab else None
    scale = band["factor"] if band else 1.0
    slope = rhs * scale
    j0_cmp, xN_cmp = r.check_base(jf, j0, xN)
    at_ctx = None
    if getattr(args, "branch_judge", False) and w is not None:
        at_ctx = {"w": w, "metric": metric, "levels": levels, "column": r.column, "jf": jf,
                  "state_at": lambda h, branch_record=None: r.nudged(d_in, h, branch_record=branch_record),
                  "smooth_deriv": lambda s_sm: scale * vdot(tl, s_sm),
                  "smooth_realised": (lambda s_sm: (lambda f: (lambda h: scale * f(h)))(
                      realised_change(r, d_in, r.adjoint(s_sm))))}
    along = realised_change(r, d_in, g)
    tay = ladder(r, args, lambda h: jf(r.nudged(d_in, h)), j0_cmp, slope, seed, xN_cmp, b["taylor_best_err"],
                 b["taylor_h"][0], realised=(lambda h: scale * along(h)),
                 **({"branch_ctx": at_ctx} if at_ctx is not None else {}))
    if stab:
        tay = V.stabilised_verdict(tay, band)
    zero = zero_check(r)
    # the transpose over the whole window state (--dot-directions N random directions from --seed, one by default):
    # pairs with no cancellation, one end field at a time, at the bar; and the random pair, read against the
    # tangent's own linearity (whole_state_transpose). THE BREAKAGE THIS PREVENTS: the one pair above is a theta bump
    # against a box mean, which reaches one corner of the transpose; a part of the step missing from one side only
    # would not show in it.
    whole = []
    first = int(getattr(args, "seed", None) or 1)
    proof = bool(getattr(args, "proof", False))
    redraw = bool(getattr(args, "dot_redraw", False))
    read = lambda r_: "not finite" if r_ is None else f"{r_:+.2f}"
    dot = _safe_dot_verdict([(lhs, rhs)], b["table"])
    for n in range(int(getattr(args, "dot_directions", None) or 1)):
        d2, w2 = random_pair(r.x0, xN, first + n)
        x = {"seed": first + n, **whole_state_transpose(r, d2, w2, xN, dot["each_within_roundings"], proof,
                                                        by_field=True,
                                                        redraw=redraw, x0=r.x0)}
        whole.append(x)
        lin, two = x["tangent_linearity"], x["redraw"]
        end_sp = x.get("end_species") or {}
        start_sp = x.get("start_species") or {}
        sp_txt = ""
        if end_sp:
            sp_txt += "; end-species, roundings: " + ", ".join(f"{k} {read(q['roundings'])}" for k, q in end_sp.items())
        if start_sp:
            sp_txt += "; start-species, roundings: " + ", ".join(
                f"{k} {read(q['roundings'])}" + _start_linearity_said(q) for k, q in start_sp.items())
        fmt_e = lambda v: "not finite" if v is None else f"{v:.9e}"
        fmt_rel = lambda v: "not finite" if v is None else f"{v:.2e}"
        fmt_f2 = lambda v: "not finite" if v is None else f"{v:.2f}"
        print(f"woof hex adjoint-test: whole-state transpose, direction {first + n}: squares pair, roundings: "
              + ", ".join(f"{k} {read(q['roundings'])}" for k, q in x["squares"].items())
              + sp_txt
              + f"; random pair <M d, w> = {fmt_e(x['lhs'])}, <d, M* w> = {fmt_e(x['rhs'])}, relative difference "
              f"{fmt_rel(x['rel'])} ({read(x['roundings'])} roundings"
              + ("" if lin is None else f"; the tangent's own linearity residual on this pair reads "
                 f"{fmt_f2(lin['floor_roundings'])} roundings, the gap is {fmt_f2(lin['gap_over_floor'])} of it")
              + ("" if two is None else f"; read again with the direction and the weight resized by "
                 f"{two['factor']:g}: {read(two['roundings'])} roundings") + ")",
              flush=True)
    # --dot-redraw (opt-in, experimental): the random pairs, each read at two sizes, are ALSO read by the plan
    # route's measured-rounding judge (woof.hex.dot_bar.judge_redraw: each direction's mean within the bar of the
    # measured rounding, no one-signed drift, no reading kept across sizes), a diagnostic beside the door's own rule:
    # a judged FAIL fails the dot part, a PASS clears nothing. THE BREAKAGE THIS PREVENTS: the word as an override.
    # Judged on the two readings alone, a transpose error that changes its reading between the sizes reads as
    # rounding and passes; the door's own rule (inside the bar, or inside the tangent's linearity residual on that
    # pair, with the squares pairs at the bar) does not use the second reading and still fails it.
    rd = None
    if redraw:
        from .. import dot_bar as DB
        rd = DB.judge_redraw([x["roundings"] for x in whole],
                             [None if x["redraw"] is None else x["redraw"]["roundings"] for x in whole],
                             DB.bar_of(b["table"]))
        print("woof hex adjoint-test: whole-state transpose, the random pairs read at two sizes (--dot-redraw, "
              "experimental; a diagnostic beside the verdict, it clears nothing the door's own rule fails): "
              + (f"{rd['words']}: {'PASS' if rd['pass'] else 'FAIL'}" if rd.get("judged")
                 else f"not judged, not a pass: {rd['why']}"), flush=True)
    # the dot test in single-precision roundings of the dot, the bar of the hrrrv5 doors (woof.hex.dot_bar): the
    # bump against the measure, the squares pairs, and the random pairs (their drift over several directions is
    # judged only when every one is inside the bar: a reading that is the tangent's rounding carries no drift)
    # zero whole-state pairs are not a check (dot_verdict fails an empty list; the refusal of --dot-directions under 1
    # keeps it from running)
    dots = _safe_dot_verdict([(x["lhs"], x["rhs"]) for x in whole], b["table"])
    all_exact = bool(whole) and all(x["exact"] for x in whole)
    dir_verdicts = [x.get("verdict", V.PASS if x["pass"] else V.FAIL) for x in whole]
    if not whole:
        whole_verdict = V.FAIL
    elif V.FAIL in dir_verdicts or (all_exact and not dots["pass"]):
        whole_verdict = V.FAIL
    elif rd is not None and rd.get("judged") and not rd["pass"]:
        whole_verdict = V.FAIL
    elif V.NOT_JUDGEABLE in dir_verdicts:
        whole_verdict = V.NOT_JUDGEABLE
    else:
        whole_verdict = V.PASS
    whole_ok = (whole_verdict == V.PASS)
    ok_zero = zero["nonzero_words"] <= b["zero_nonzero_words"]
    dot_part = V.FAIL if (not dot["pass"] or whole_verdict == V.FAIL) else whole_verdict
    verdicts = {"dot": dot_part, "taylor": tay["verdict"],
                "zero": V.PASS if ok_zero else V.FAIL}
    if at_ctx is not None:
        verdict = V.overall(verdicts, branch_records=[tay["branch_record"]]
                            if isinstance(tay.get("branch_record"), dict) else None)
    else:
        verdict = V.overall(verdicts)
    worst = max((abs(x) for x in dots["readings"] if x is not None), default=0.0)
    sq = [q for x in whole for q in (
        list(x["squares"].values())
        + list((x.get("end_species") or {}).values())
        + list((x.get("start_species") or {}).values())
    )]
    worst_sq = max((abs(q["roundings"]) for q in sq if q["roundings"] is not None
                    and not q.get("consistent_with_tangent_rounding")), default=0.0)
    by_lin = [(k, q) for x in whole for k, q in (x.get("start_species") or {}).items()
              if q.get("consistent_with_tangent_rounding")]
    sq_ok = bool(whole) and all(x["squares_pass"] for x in whole)
    end_sp_ok = bool(whole) and all(x.get("end_species_pass", True) for x in whole)
    start_sp_ok = bool(whole) and all(x.get("start_species_pass", True) for x in whole)
    floors = [x["tangent_linearity"] for x in whole if x["tangent_linearity"] is not None]
    if not whole:
        said = " (no random direction was read: zero comparisons are not a check)"
    elif all_exact:
        said = "" if dots["pass"] else " (drifting)"
    elif all(x["exact"] or x["consistent_with_tangent_rounding"] for x in whole):
        said = (f" (over the bar; at most {max(f['gap_over_floor'] for f in floors):.2f} of the binary32 tangent's own "
                f"linearity residual on that pair, which reads up to {max(f['floor_roundings'] for f in floors):.2f} "
                "roundings: the tangent's rounding, not resolved to the bar)")
    else:
        said = (" (over the bar: --proof holds the random pair to it)" if proof else
                " (over the bar and beyond the tangent's own linearity residual)")
    parts = [f"dot {read(dot['readings'][0])} roundings (bar {dot['each_within_roundings']:g}; relative "
             f"{dot_rel:.2e})",
             f"whole-state transpose over {len(whole)} random direction{'s' if len(whole) != 1 else ''}: squares "
             f"pair{'s' if len(sq) != 1 else ''} worst {worst_sq:.2f} roundings over {len(sq)}"
             + _squares_said(whole, sq_ok)
             + ("" if not by_lin else
                "; start-species pair" + ("s" if len(by_lin) != 1 else "") + " over the bar within the binary32 "
                "tangent's own linearity residual on that pair: " + ", ".join(
                    f"{k} {read(q['roundings'])} ({q['tangent_linearity']['gap_over_floor']:.2f} of it)"
                    for k, q in by_lin))
             + f"; random pair worst {worst:.2f} roundings" + said
             + ("" if rd is None else
                (f"; --dot-redraw (diagnostic): {'PASS' if rd['pass'] else 'FAIL'} on this window's measured rounding, "
                 f"{rd['sigma']:.2f} roundings a reading" if rd.get("judged")
                 else f"; --dot-redraw (diagnostic): not judged: {rd['why']}")),
             f"gradient against the forward from x0 +/- h d: {tay['verdict']}: {tay['reason']}",
             f"zero direction: {zero['nonzero_words']} nonzero words"]
    if stab:
        parts.insert(0, V.STABILISED_POLICY)
    V.print_rows("adjoint-test", tay)
    line = V.line("adjoint-test", verdict, parts)
    print(line, flush=True)
    r.receipt({"metric": {"name": metric, "region": where, "levels": _levels_meta(metric, levels), "J": j0},
               "direction": dmeta, "check": {"verdict": verdict, "pass": verdict == V.PASS, "offered": V.is_offered(verdict), "parts": verdicts,
               "line": line, "bars": _bars_doc(b), "dot": {"lhs": lhs, "rhs": rhs, "rel": dot_rel, **dot},
               "whole_state_transpose": {"directions": whole, **dots, "pass": whole_ok,
                                                           "squares_pass": sq_ok,
                                                           "end_species_pass": end_sp_ok,
                                                           "start_species_pass": start_sp_ok,
                                                           "random_pairs_exact": all_exact,
                                                           "random_pair_floors": RANDOM_PAIR_FLOORS,
                                                           "redraw": rd}, "taylor": tay,
               "zero": {**zero, "pass": ok_zero}}, "exit": V.exit_code(verdict)})
    return V.exit_code(verdict)


def _tangent(r: Run, args) -> int:
    from .. import ad_doors as D
    b = bars()
    d, dmeta = direction_bump(r, args)
    xN = r.forward()
    tl = r.tangent(d)
    # the built-in check (the table's FD check): the tangent's prediction of a measure, <w, M d>, against the forward
    # run again from x0 + h d; the measure is the adjoint-test's (theta_m in a circle 1.25 bump radii round the bump)
    metric = "theta_m"
    w, where, levels = region_weights(r, args, "adjoint-test")
    jf = _jfun(metric, w, levels)
    seed = metric_seed(xN, metric, w, levels)
    slope = vdot(tl, seed)
    # no gradient here, so each size's derivative is the tangent's along the nominal step h d
    j0_cmp, xN_cmp = r.check_base(jf, jf(xN), xN)
    zero = {"run": False, "why": "adjoint-test runs the zero direction"}
    fields = _tangent_fields(xN, tl)
    # every field the door writes is checked itself, on the same forwards as the measure (tangent_field_probes), in
    # binary64; the file holds it rounded to binary32 (2**-24 of each word, far under any bar)
    probes = tangent_field_probes(_tangent_fields(xN, tl, np.float64), xN_cmp)
    seen = {name: {} for name, p in probes.items() if p.get("J")}

    def j_at(h):
        x = r.nudged(d, h)
        for name in seen:
            seen[name][h] = probes[name]["J"](x)
        return jf(x)
    fd_bar = float(load_fd_bar())
    tay = ladder(r, args, j_at, j0_cmp, slope, seed, xN_cmp, fd_bar, b["taylor_h"][0])
    checks = field_checks(r, args, tay, probes, seen, xN_cmp, fd_bar)
    fields_verdict, offered, _ = V.multipliers_overall({f: c for f, c in checks.items() if c.get("verdict")})
    verdict = V.overall({"taylor": tay["verdict"], "fields": fields_verdict})
    keep = {f: fields[f] for f in kept_fields(checks, offered, verdict)}
    out_of = {f: fields[f] for f in fields if f not in keep}
    if keep:
        D.write_mesh_fields(r.out / "tangent.nc", keep, {"suite": SUITE, "mesh": r.mesh["mesh"], "steps": r.steps},
                            coords=D.mesh_coordinates(r.geometry))
    unchecked = write_unchecked(r, "tangent", out_of, checks, {"suite": SUITE, "mesh": r.mesh["mesh"],
                                                               "steps": r.steps})
    V.print_rows("tangent", tay)
    line = V.line("tangent", verdict, [f"the tangent's prediction of {metric} ({where}) against the forward from "
                                       f"x0 +/- h d: {tay['reason']}", fields_said(checks)])
    print(line, flush=True)
    kept = withhold("tangent", verdict, [r.out / "tangent.nc"])
    r.receipt({"direction": dmeta, "outputs": {"tangent": kept[0] if keep else None, "fields": list(keep),
                                               "unchecked": unchecked},
               "check": {"verdict": verdict, "pass": verdict == V.PASS, "offered": verdict in V.OFFERED, "line": line,
                         "taylor": tay, "fields": checks, "zero": zero, "bars": _bars_doc(b)},
               "exit": V.EXIT[verdict]})
    return V.EXIT[verdict]


def kept_fields(checks: dict, offered: list, verdict: str) -> list:
    """The fields that go in the door's own file: when the door's verdict offers it, the fields whose own check
    offered them; when it does not (the file is then renamed NAME.FAILED-CHECK / NAME.NOT-JUDGEABLE by withhold),
    every field that was checked. A field not checked is never in it."""
    if verdict in V.OFFERED:
        return [f for f in checks if f in offered]
    return [f for f, c in checks.items() if c.get("verdict")]


def _tangent_fields(xN: dict, tl: dict, dtype=np.float32) -> dict:
    rho = np.asarray(xN["rho"], np.float64)
    dth = (np.asarray(tl["rho_theta"], np.float64) - theta_m(xN) * np.asarray(tl["rho"], np.float64)) / rho
    fields = {"theta_m_tl": (dth.astype(dtype), "K", "tangent of modified potential temperature at the window "
                             "end", "cell"),
              "qv_tl": (np.asarray(tl["scalars"][0], dtype), "kg kg-1", "tangent of water vapour at the window "
                        "end", "cell"),
              "rho_tl": (np.asarray(tl["rho"], dtype), "kg m-3", "tangent of dry density", "cell"),
              "rho_u_tl": (np.asarray(tl["rho_u"], dtype), "kg m-2 s-1", "tangent of edge-normal momentum",
                           "edge"),
              "rho_w_tl": (np.asarray(tl["rho_w"], dtype), "kg m-2 s-1", "tangent of vertical momentum",
                           "interface")}
    return fields


#: what each exported field is of the window state: (the state key, the scalar index or None, or "theta_m")
FIELD_OF = {"theta_m_tl": "theta_m", "qv_tl": ("scalars", 0), "rho_tl": ("rho", None), "rho_u_tl": ("rho_u", None),
            "rho_w_tl": ("rho_w", None), "dJ_dtheta_m": "theta_m", "dJ_dqv": ("scalars", 0),
            "dJ_drho": ("rho", None), "dJ_drho_u": ("rho_u", None), "dJ_drho_w": ("rho_w", None)}


def _part(x: dict, where) -> np.ndarray:
    if where == "theta_m":
        return theta_m(x)
    key, i = where
    a = np.asarray(x[key], np.float64)
    return a[i] if i is not None else a


def _seed_on(x: dict, where, s: np.ndarray) -> dict:
    """d<s, part(x)>/dx at x, in the state's keys (for the noise floor of that measure)."""
    if where == "theta_m":
        rho = np.asarray(x["rho"], np.float64)
        return {"rho_theta": s / rho, "rho": -s * np.asarray(x["rho_theta"], np.float64) / rho ** 2}
    key, i = where
    if i is None:
        return {key: s}
    full = np.zeros(np.asarray(x[key]).shape, np.float64)
    full[i] = s
    return {key: full}


def tangent_field_probes(fields: dict, xN: dict) -> dict:
    """For each field the tangent door writes, the measure that checks it: J_f(x) = <s, F_f(x)> over the window-end
    state, s = T / <T, T> with T the field in binary64 (the file holds it rounded to binary32), so the tangent predicts dJ_f = <s, T> = 1 along the
    door's direction and a field off by a fraction reads that fraction in its own ladder. A field that is zero
    everywhere has nothing to project on and is not checked.

    THE BREAKAGE THIS PREVENTS: the door checked one theta measure and wrote five fields under its verdict; a vapour
    tangent 3 per cent off was written to tangent.nc under --proof PASS."""
    out = {}
    for name, (arr, *_rest) in fields.items():
        where = FIELD_OF[name]
        t = np.asarray(arr, np.float64)
        norm = float(np.sum(t * t))
        if not norm or not math.isfinite(norm):
            out[name] = {"why": "the tangent is zero on this field (or not finite): nothing to check it along"}
            continue
        s = t / norm
        out[name] = {"J": (lambda x, s=s, where=where: float(np.sum(s * _part(x, where)))),
                     "slope": float(np.sum(s * t)), "seed": _seed_on(xN, where, s)}
    return out


def field_checks(r, args, main: dict, probes: dict, seen: dict, xN_cmp: dict, bar: float) -> dict:
    """Each exported field's own centred ladder, on the sizes and forwards of the door's ``main`` ladder (``seen``:
    each field's measure at every x0 +/- h d the main ladder ran), judged by the same verdict. A field with no probe,
    or whose ladder did not run, is not checked and says why."""
    sizes = [row["h"] for row in main.get("rows", [])]
    proof = bool(getattr(args, "proof", False))
    cprec = "f64" if r.check_precision == "f64" else r.precision
    out = {}
    for name, p in probes.items():
        if not p.get("J"):
            out[name] = {"verdict": None, "checked": False, "reason": p["why"]}
            continue
        if not sizes or any(h not in seen[name] or -h not in seen[name] for h in sizes):
            out[name] = {"verdict": V.NOT_JUDGEABLE, "checked": False,
                         "reason": f"its ladder did not run ({main.get('reason')})"}
            continue
        floor = V.noise_floor(p["seed"], xN_cmp, cprec)
        doc = V.centred_ladder(lambda h, m=seen[name]: m[h], p["J"](xN_cmp), p["slope"], sizes, floor, bar,
                               proof=proof)
        out[name] = {"verdict": doc["verdict"], "checked": True, "reason": doc["reason"], "ladder": doc}
        print(f"woof hex {r.door}: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}", flush=True)
    return out


def withheld_by(verdict: str, main: str, withheld: list[str]) -> list[str]:
    """The words that lead the sensitivity door's line when the gradient's own ladder agrees and the result is
    withheld for other fields, else nothing. THE BREAKAGE THIS PREVENTS: that line began with the temperature ladder's
    sizes outside the bar, which do not withhold anything there, and was read as the cause (19 Dec 2026)."""
    if V.is_offered(verdict) or not V.is_offered(main) or not withheld:
        return []
    return [f"withheld for {', '.join(withheld)}, not for the temperature gradient, whose own ladder reads {main}"]


def fields_said(checks: dict) -> str:
    return "each field written checked itself: " + ", ".join(
        f"{f} {c['verdict'] or 'NOT CHECKED'}" for f, c in checks.items())


def _publish_lock(out_dir: Path):
    """OS-managed exclusive cross-process lock around publication + receipt writing so concurrent runs sharing
    an output directory never interleave canonical NetCDF writes/deletes with receipt.json writes, and a
    crashed publisher never leaves a stale lock behind (``fcntl.flock`` on POSIX, ``msvcrt.locking`` on Windows)."""
    import contextlib

    @contextlib.contextmanager
    def _cm():
        lock_path = out_dir / ".sensitivity.publish.lock"
        try:
            import fcntl
        except ImportError:
            import msvcrt
            with open(lock_path, "a+b") as fh:
                fh.seek(0)
                if fh.tell() == 0:
                    fh.write(b"\0")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            return
        with open(lock_path, "a+b") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    return _cm()


def _write_mesh_atomic(path: Path, fields: dict, attrs: dict, coords) -> None:
    """Write ``fields`` to a unique sibling staging file and atomically replace ``path``, so an interrupted or
    concurrent write never leaves a partial, colliding, or stale NetCDF artifact under the published name."""
    from .. import ad_doors as D
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.", suffix=f".tmp{path.suffix}")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        D.write_mesh_fields(tmp, fields, attrs, coords=coords)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def unchecked_names(fields: dict, checks: dict) -> dict:
    """``fields`` with each one's own words (its long_name in the file) led by what its check said of it."""
    return {f: (data, units, f"not a checked derivative ({(checks.get(f) or {}).get('verdict') or 'not checked'}): {what}", grid)
            for f, (data, units, what, grid) in fields.items()}


def write_unchecked(r, door: str, fields: dict, checks: dict, attrs: dict) -> str | None:
    """The fields whose own check did not offer them are written apart, as NAME.UNCHECKED.nc, never under the
    door's verified name; the door names each and why. Removes any stale NAME.UNCHECKED.nc when none are withheld."""
    from .. import ad_doors as D
    path = r.out / f"{door}.UNCHECKED.nc"
    if not fields:
        if path.exists():
            path.unlink(missing_ok=True)
        return None
    _write_mesh_atomic(path, unchecked_names(fields, checks),
                       {**attrs, "checked": "no: these fields are not a checked derivative"},
                       coords=D.mesh_coordinates(r.geometry))
    for f in fields:
        c = checks.get(f) or {}
        print(f"woof hex {door}: gfs_v17: {f} is NOT a checked derivative ({c.get('verdict') or 'not checked'}: "
              f"{c.get('reason', 'not checked')}); written to {path.name}, not to {door}.nc", flush=True)
    return str(path)


#: Canonical full set of sensitivity fields the gfs_v17 sensitivity door is required to export and verify.
EXPECTED_SENSITIVITY_FIELDS = ("dJ_dtheta_m", "dJ_dqv", "dJ_drho", "dJ_drho_u", "dJ_drho_w")
#: the field the command draws, and what each one is a gradient by, in plain words
LEAD_FIELD = "dJ_dtheta_m"
FIELD_WORDS = {"dJ_dtheta_m": "temperature", "dJ_dqv": "water vapour", "dJ_drho": "density",
               "dJ_drho_u": "horizontal momentum", "dJ_drho_w": "vertical momentum"}


def in_plain_words(checks: dict, offered: list, verdict: str, files: dict, proof: bool = False, reach: dict | None = None) -> str:
    """The sensitivity door's last line: which fields passed, which were not judged, which were found wrong, and the file each
    is in. ``files``: {"offered": path, "kept": path, "unchecked": path, "maps": [paths]}, None for one not written. ``reach``:
    what a 1 K edit gets, said where the model does not answer the temperature gradient in full."""
    def named(fs) -> str:
        return ", ".join(f"{f} ({FIELD_WORDS[f]})" if f in FIELD_WORDS else f for f in fs)
    base = lambda p: Path(p).name if p else None
    word = {f: c.get("verdict") for f, c in checks.items()}
    wrong = [f for f in checks if word[f] == V.FAIL]
    said = []
    if verdict == V.FAIL:
        said.append(f"found wrong: {named(wrong) or 'the gradient'}. One reverse run gives every field, so none of them is offered"
                    + (f"; they are kept in {base(files.get('kept'))}" if files.get("kept") else ""))
    else:
        edits = [f for f in offered if word[f] == V.HOLDS]
        passed = [f for f in offered if f not in edits]
        left = [f for f in checks if f not in offered]
        where = f", in {base(files.get('offered'))}" if files.get("offered") else ""
        if passed:
            said.append("passed: " + ", ".join(f"{named([f])} {word[f]}" for f in passed) + where)
        if edits:
            said.append(f"followed by the model at the size of an edit, not judged as an exact derivative: {named(edits)}{where}")
        if word.get(LEAD_FIELD) in (V.RIGHT, V.HOLDS) and (reach or {}).get("words"):
            said.append(reach["words"])
        if left and proof:
            said.append(f"--proof offers a result only where every field reads PASS, and these do not: {named(left)}")
        elif left:
            apart = [base(files.get(k)) for k in ("kept", "unchecked") if files.get(k)]
            said.append(f"not judged: {named(left)}" + (f", kept apart in {' and '.join(apart)} and not to be used as a checked gradient"
                                                        if apart else ""))
    if files.get("maps"):
        said.append(f"the map is of {named([LEAD_FIELD])}: {', '.join(base(p) for p in files['maps'])}")
    return "woof hex sensitivity: " + ". ".join(x[0].upper() + x[1:] for x in said) + "."


def _sensitivity_fields(r: Run, x0: dict, g: dict) -> dict:
    rho = np.asarray(x0["rho"], np.float64)
    return {
        "dJ_dtheta_m": ((np.asarray(g["rho_theta"]) * rho).astype(np.float32), "J K-1",
                        "sensitivity to modified potential temperature at the start (rho held)", "cell"),
        "dJ_dqv": (np.asarray(g["scalars"][0], np.float32), "J (kg kg-1)-1",
                   "sensitivity to the water vapour mixing ratio at the start", "cell"),
        "dJ_drho": (np.asarray(g["rho"], np.float32), "J (kg m-3)-1", "sensitivity to dry density (rho_theta held)",
                    "cell"),
        "dJ_drho_u": (np.asarray(g["rho_u"], np.float32), "J (kg m-2 s-1)-1",
                      "sensitivity to edge-normal momentum at the start", "edge"),
        "dJ_drho_w": (np.asarray(g["rho_w"], np.float32), "J (kg m-2 s-1)-1",
                      "sensitivity to vertical momentum at the start", "interface"),
    }


def _state_pair_digest(xp: dict, xm: dict, keys: list[str]) -> str:
    h = hashlib.sha256()
    for k in keys:
        ap = np.ascontiguousarray(xp[k])
        am = np.ascontiguousarray(xm[k])
        h.update(k.encode("utf-8"))
        h.update(str(ap.dtype).encode("utf-8"))
        h.update(ap.tobytes())
        h.update(am.tobytes())
    return h.hexdigest()


def _preflight_step(r, d: dict, gf: dict, h: float, floor: float, bar: float) -> dict:
    """Realised displacement check at step size ``h`` without running any forward: computes p_+, p_-,
    D = (p_+ - p_-) / 2, q = floor / |D|, and a content digest of the represented ``(x_+, x_-)`` pair."""
    h = float(h)
    if not (h > 0.0 and math.isfinite(h)):
        return {"h": h, "admissible": False, "reason": "non-positive or non-finite step size"}
    keys = [k for k in d if k in gf and np.any(np.asarray(d[k]))]
    if not keys:
        return {"h": h, "admissible": False, "reason": "zero direction"}
    xp = r.start_of(d, h)
    xm = r.start_of(d, -h)
    p_plus = float(sum(np.sum(np.asarray(gf[k], np.float64)
                              * (np.asarray(xp[k], np.float64) - np.asarray(r.x0[k], np.float64))) for k in keys))
    p_minus = float(sum(np.sum(np.asarray(gf[k], np.float64)
                               * (np.asarray(xm[k], np.float64) - np.asarray(r.x0[k], np.float64))) for k in keys))
    D = 0.5 * (p_plus - p_minus)
    q = (floor / abs(D)) if (D != 0.0 and math.isfinite(D)) else math.inf
    finite = math.isfinite(p_plus) and math.isfinite(p_minus) and math.isfinite(D) and math.isfinite(q)
    opp = (p_plus != 0.0) and (p_minus != 0.0) and ((p_plus > 0.0) != (p_minus > 0.0))
    admissible = bool(finite and opp and D != 0.0 and q < bar)
    digest = _state_pair_digest(xp, xm, keys) if admissible else None
    return {"h": h, "p_plus": _json_num(p_plus), "p_minus": _json_num(p_minus), "D": _json_num(D),
            "q": _json_num(q), "state_digest": digest, "admissible": admissible}


def _zero_gradient_probe(r, name: str, where, jf, j0_cmp: float, floor: float, top: float) -> dict:
    """When an exported sensitivity field is reported identically zero, probe along a deterministic non-zero
    direction on that field. A contradiction (FAIL) requires finite, resolved, steady evidence of a nonzero
    FIRST-ORDER term across two distinct sizes (so a correct zero derivative with higher-order curvature such as
    J(t) = t^3, or a non-finite forward, yields NOT JUDGEABLE rather than a false FAIL)."""
    from woof.ad import gates as G
    refusal = parity_refusal(r)
    if refusal:
        return {"verdict": V.NOT_JUDGEABLE, "checked": False, "reason": refusal, "rows": []}
    arr0 = _part(r.x0, where)
    size = _scaled_rms(arr0)
    if size is None or size == 0.0:
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [],
                "reason": "reported gradient is zero and the input field has zero/non-finite RMS: not judgeable"}
    amp = FIELD_STEP * size
    idx = np.arange(arr0.size, dtype=np.float64).reshape(arr0.shape)
    pat = 0.5 + 0.5 * np.cos(idx * 0.73 + 0.19)
    part = pat * amp
    # Quantize probe entries to exact multiples of 4 * u_pos(x0) (exact power-of-2 f32 ULP above |x0|) so that
    # dyadic steps +/-top and +/-(top/2) produce BITWISE SYMMETRIC displacements (xp - x0) == -(xm - x0) even at
    # exact binary32 powers of two (eliminating asymmetric-ULP quadratic aliasing on smooth zero-gradient maps).
    a0_f32 = np.abs(np.asarray(arr0, np.float32))
    eps32 = float(np.finfo(np.float32).eps)
    tiny32 = float(np.finfo(np.float32).tiny)
    exp2 = np.where(a0_f32 > 0.0, np.floor(np.log2(np.maximum(a0_f32.astype(np.float64), tiny32))), -126.0)
    u_pos = np.maximum(np.ldexp(np.ones_like(exp2), exp2.astype(np.int64) - 23), tiny32)
    step_unit = 4.0 * u_pos
    q_cnt = np.round(part / step_unit)
    q_cnt = np.where((q_cnt == 0.0) & (part != 0.0), np.sign(part), q_cnt)
    part_sym = q_cnt * step_unit
    if np.all(np.isfinite(part_sym)) and np.any(part_sym):
        part = part_sym
    d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
    d.update(_seed_on(r.x0, where, part))
    keys = [k for k in d if np.any(d[k])]

    def _probe_at(h: float):
        xp, xm = r.start_of(d, h), r.start_of(d, -h)
        moved = any(np.any(np.asarray(xp[k]) != np.asarray(r.x0[k])) or np.any(np.asarray(xm[k]) != np.asarray(r.x0[k]))
                    for k in keys)
        if not moved:
            return None
        sym_ok = all(
            np.array_equal(
                np.asarray(xp[k], np.float64) - np.asarray(r.x0[k], np.float64),
                -(np.asarray(xm[k], np.float64) - np.asarray(r.x0[k], np.float64)),
            )
            for k in keys
        )
        dig = _state_pair_digest(xp, xm, keys)
        jp = float(jf(r.nudged(d, h)))
        jm = float(jf(r.nudged(d, -h)))
        djp = jp - j0_cmp
        djm = jm - j0_cmp
        diff = abs(jp - jm)
        slope_est = (jp - jm) / (2.0 * h)
        finite = all(math.isfinite(v) for v in (jp, jm, j0_cmp, djp, djm, diff, slope_est))
        if not finite:
            return {"h": float(h), "J_plus": _json_num(jp), "J_minus": _json_num(jm),
                    "dJ_plus": None, "dJ_minus": None,
                    "abs_diff": None, "centred": None,
                    "floor": float(floor), "state_digest": dig, "finite": False, "symmetric": sym_ok}
        return {"h": float(h), "J_plus": _json_num(jp), "J_minus": _json_num(jm),
                "dJ_plus": _json_num(djp), "dJ_minus": _json_num(djm),
                "abs_diff": _json_num(diff), "centred": _json_num(slope_est),
                "floor": float(floor), "state_digest": dig, "finite": True, "symmetric": sym_ok}

    def _is_odd_first_order(row: dict) -> bool:
        """True only when +h and -h took bitwise-symmetric represented steps and moved J in opposite directions
        with small even-vs-odd asymmetry (excluding pure even curvature such as smooth quadratics)."""
        if not row.get("symmetric", False):
            return False
        djp, djm = row["dJ_plus"], row["dJ_minus"]
        if djp is None or djm is None or djp == 0.0 or djm == 0.0:
            return False
        if (djp > 0.0) == (djm > 0.0):
            return False
        denom = abs(djp - djm)
        if not (denom > 0.0 and math.isfinite(denom)):
            return False
        asym = abs(djp + djm) / denom
        return math.isfinite(asym) and asym <= float(G.FIRST_ORDER_STEADY)

    r1 = _probe_at(float(top))
    if r1 is None:
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [],
                "reason": "reported gradient is zero and the probe step rounds away in the input state: not judgeable"}
    if not r1["finite"]:
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [r1],
                "reason": f"reported gradient is zero and probe at +/-{top:g} produced non-finite J/difference: not judgeable"}
    if r1["abs_diff"] <= 2.0 * floor:
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [r1],
                "reason": (f"reported gradient is zero everywhere (probe at +/-{top:g} moved J by {r1['abs_diff']:.3e} "
                           f"<= 2 * noise floor {2.0 * floor:.3e}): zero sensitivity cannot be proved over all directions")}
    if not _is_odd_first_order(r1):
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [r1],
                "reason": (f"reported gradient is zero; probe at +/-{top:g} showed asymmetric/non-odd response "
                           f"(dJ+={r1['dJ_plus']:.3e}, dJ-={r1['dJ_minus']:.3e}, symmetric={r1['symmetric']}), "
                           "consistent with curvature or asymmetric rounding rather than a nonzero derivative")}
    # Confirm a steady odd first-order slope across a full 2-decade dyadic ladder (top, top/2, ..., top/128)
    # stopping immediately if any size breaks steadiness or symmetry, so odd higher-order polynomials
    # (e.g. t^3, 5t^3-4t^5, 21t^3-84t^5+64t^7) cannot trigger a false FAIL while a genuine nonzero linear
    # sensitivity contradicts the zero gradient cleanly.
    rows = [r1]
    seen_digs = {r1["state_digest"]}
    c_ref = r1["centred"]
    steady_count = 1
    for pwr in range(1, 8):
        hk = float(top) / (2.0 ** pwr)
        rk = _probe_at(hk)
        if rk is None:
            break
        rows.append(rk)
        if (not rk["finite"] or rk["state_digest"] in seen_digs
                or rk["abs_diff"] <= 2.0 * floor or not _is_odd_first_order(rk)):
            break
        seen_digs.add(rk["state_digest"])
        ck = rk["centred"]
        same_s = (c_ref > 0.0 and ck > 0.0) or (c_ref < 0.0 and ck < 0.0)
        if not (same_s and abs(ck - c_ref) / max(abs(ck), abs(c_ref)) <= float(G.FIRST_ORDER_STEADY)):
            return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": rows,
                    "reason": (f"reported gradient is zero; probe slope moved at h={hk:g} ({ck:.3e} vs {c_ref:.3e} "
                               f"at h={top:g}), consistent with odd higher-order curvature rather than a nonzero "
                               "first-order derivative: not judgeable")}
        steady_count += 1
    span = rows[0]["h"] / rows[steady_count - 1]["h"] if steady_count >= 2 else 1.0
    if steady_count >= 5 and span >= 16.0:
        return {"verdict": V.FAIL, "checked": True, "rows": rows,
                "reason": (f"reported gradient is identically zero, yet a deterministic symmetric probe on {name} "
                           f"measured a steady odd first-order slope ({c_ref:.3e}) across {steady_count} dyadic sizes "
                           f"(h={rows[0]['h']:g} down to h={rows[steady_count - 1]['h']:g}): zero gradient contradicted")}
    return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": rows,
            "reason": (f"reported gradient is zero; only {steady_count} symmetric resolved dyadic size(s) "
                       f"(span {span:g}x) remained above the noise floor: not judgeable")}


def _validate_exported_payload(name: str, where, raw_g: dict, fields: dict) -> tuple[np.ndarray | None, dict | None]:
    """Validate the actual exported f32 array in ``fields[name][0]`` bitwise against ``raw_g`` cast to f32.
    Catches missing fields, malformed tuples (len != 4), shape mismatches, f32 overflow/non-finites, underflow
    to zero, and any elementwise discrepancy (including subnormal sign flips or FLT_MAX mismatches) while
    returning the exact f64 gradient so binary64 second-order Taylor ladders are not capped at a 3e-8 f32 floor."""
    if name not in fields:
        return None, {"verdict": V.FAIL, "checked": True, "rows": [],
                      "reason": f"{name} missing from exported sensitivity fields"}
    entry = fields[name]
    if not isinstance(entry, (tuple, list)) or len(entry) != 4:
        return None, {"verdict": V.FAIL, "checked": True, "rows": [],
                      "reason": f"exported {name} entry is malformed (expected 4-tuple (array, units, desc, loc))"}
    raw_t = _part(raw_g, where)
    exported = np.asarray(entry[0])
    if exported.shape != raw_t.shape:
        return None, {"verdict": V.FAIL, "checked": True, "rows": [],
                      "reason": f"exported {name} shape {exported.shape} disagrees with gradient shape {raw_t.shape}"}
    if not np.all(np.isfinite(exported)):
        return None, {"verdict": V.FAIL, "checked": True, "rows": [],
                      "reason": f"exported {name} payload contains non-finite values (e.g. f32 overflow)"}
    if not np.all(np.isfinite(raw_t)):
        return None, {"verdict": V.FAIL, "checked": True, "rows": [],
                      "reason": f"raw gradient for {name} contains non-finite values"}
    exp64 = exported.astype(np.float64, copy=False)
    expected_f32 = raw_t.astype(np.float32)
    if not np.all(np.isfinite(expected_f32)):
        return None, {"verdict": V.FAIL, "checked": True, "rows": [],
                      "reason": f"f32 cast of {name} gradient overflowed to non-finite values"}
    raw_peak = float(np.max(np.abs(raw_t))) if raw_t.size else 0.0
    exp_peak = float(np.max(np.abs(exp64))) if exp64.size else 0.0
    if raw_peak > 0.0 and exp_peak == 0.0:
        return None, {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [],
                      "reason": f"exported f32 payload for {name} underflowed to all zero while f64 gradient was nonzero"}
    if raw_t.size:
        exp_f32 = expected_f32.astype(np.float64)
        # Exact binary32 equality (handles subnormals, +2^-200 -> -2^-149 sign flips, and FLT_MAX cleanly).
        if not np.array_equal(exp64, exp_f32):
            elem_err = np.abs(exp64 - exp_f32)
            worst_idx = int(np.argmax(elem_err))
            return None, {"verdict": V.FAIL, "checked": True, "rows": [],
                          "reason": (f"exported payload for {name} disagrees elementwise with f32-rounded gradient "
                                     f"(max diff {float(elem_err.ravel()[worst_idx]):.3e})")}
    return raw_t, None


def field_ladder_top(slope: float, floor: float, bar: float, first: float) -> float:
    """Where a sensitivity field's own full ladder (--check-all, --proof) begins: ``first``, or, when less than a
    decade of sizes up to it is resolved (floor / (h |J'd|) under the bar), the size that gives a decade, at most
    FIELD_REACH (whose note names the breakage)."""
    need = 10.0 * float(floor) / (float(bar) * abs(float(slope))) if slope else 0.0
    return float(first) if need <= first else min(FIELD_REACH, need * 1.001)


def check_secondary_field(r, name: str, where, t: np.ndarray, jf, j0_cmp: float, seed: dict, xN_cmp: dict,
                          bar: float, top: float, reach: float | None = None) -> dict:
    """Default directional check for a secondary sensitivity field (dJ_dqv, dJ_drho, dJ_drho_u, dJ_drho_w):
    two distinct represented resolved sizes on the sqrt(10) grid through h_f* = min(top, max(1e-4, 4*floor/(bar*S))),
    preflighted on the actual represented displacements without spending forwards, plus a third distinct resolved
    grid size when the first two are ambiguous (e.g. a nonlinear coarse point or cubic cancellation).

    ``reach`` (FIELD_REACH from the door): the cap used in place of ``top`` when fewer than two sizes up to ``top``
    resolve the field. The bar, the two sizes, the steadiness and the asymmetry asked for are the same. A steady miss
    read there is NOT JUDGEABLE, not FAIL: a forward that bends at a large step reads the same as a wrong derivative,
    and no smaller size is resolved that could tell them apart."""
    refusal = parity_refusal(r)
    if refusal:
        return {"verdict": V.NOT_JUDGEABLE, "checked": False, "reason": refusal, "rows": []}
    cprec = "f64" if r.check_precision == "f64" else r.precision
    floor = V.noise_floor(seed, xN_cmp, cprec)
    if not np.all(np.isfinite(t)):
        return {"verdict": V.FAIL, "checked": True, "rows": [],
                "reason": f"{name} contains non-finite values"}
    peak = float(np.max(np.abs(t))) if t.size else 0.0
    if peak == 0.0:
        return _zero_gradient_probe(r, name, where, jf, j0_cmp, floor, top)
    arr0 = _part(r.x0, where)
    size = _scaled_rms(arr0)
    if size is None or size == 0.0:
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [], "noise_floor": floor,
                "reason": f"input field for {name} is zero everywhere (or non-finite): field-scaled direction is zero"}
    part = (t / peak) * (FIELD_STEP * size)
    if not (np.all(np.isfinite(part)) and np.any(part)):
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [], "noise_floor": floor,
                "reason": f"field-scaled direction for {name} is non-representable (overflow/underflow)"}
    d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
    d.update(_seed_on(r.x0, where, part))
    gf = _seed_on(r.x0, where, t)
    slope = abs(vdot(d, gf))
    if not (slope > 0.0 and math.isfinite(slope)):
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [], "noise_floor": floor,
                "reason": f"computed directional slope for {name} underflowed or overflowed ({slope!r}): not judgeable"}

    sqrt10 = math.sqrt(10.0)

    def _grid(cap: float) -> tuple[float, list[float], int]:
        star = min(cap, max(1e-4, (4.0 * floor) / (bar * slope))) if floor > 0.0 else min(cap, 1e-4)
        # Strict sqrt(10) grid THROUGH star strictly bounded by <= cap (never overshooting it).
        up_pts: list[float] = []
        c = star
        for _ in range(25):
            if c > cap:
                break
            up_pts.append(c)
            c *= sqrt10
        down_pts = [star / (sqrt10 ** k) for k in range(1, 25)]
        # Descending grid (largest <= cap first); star sits at index len(up_pts) - 1.
        return star, list(reversed(up_pts)) + down_pts, len(up_pts) - 1

    def _next_distinct(grid: list[float], indices: list[int], seen_digests: set[str], seen_idx: set[int]):
        for idx in indices:
            if idx < 0 or idx >= len(grid) or idx in seen_idx:
                continue
            pf = _preflight_step(r, d, gf, grid[idx], floor, bar)
            if pf["admissible"] and pf["state_digest"] not in seen_digests:
                return idx, pf
        return None, None

    def _pair(grid: list[float], k_star: int):
        # Search upward from k_star toward the cap along the strict sqrt(10) grid for the first resolved size, then
        # prefer the next finer size (k1 + 1), else coarser on-grid sizes toward the cap.
        k1, pf1 = _next_distinct(grid, list(range(k_star, -1, -1)), set(), set())
        if pf1 is None:
            return None, None, None, None
        k2, pf2 = _next_distinct(grid, [k1 + 1] + list(range(k1 - 1, -1, -1)), {pf1["state_digest"]}, {k1})
        return k1, pf1, k2, pf2

    H = float(top)
    h_star, grid, k_star = _grid(H)
    k1, pf1, k2, pf2 = _pair(grid, k_star)
    reached = False
    if pf2 is None and reach is not None and float(reach) > H:
        wide_star, wide_grid, wide_k = _grid(float(reach))
        wide = _pair(wide_grid, wide_k)
        if wide[3] is not None:
            h_star, grid, k_star, reached = wide_star, wide_grid, wide_k, True
            k1, pf1, k2, pf2 = wide
        elif pf1 is None:
            H = float(reach)
    if pf1 is None:
        return {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [], "noise_floor": floor,
                "h_star": _json_num(h_star), "direction": f"the field itself, {FIELD_STEP:.4g} of the variable's rms at its peak",
                "reason": (f"no step size on the sqrt(10) grid up to h={H:g} resolves {name} above the noise floor "
                           f"{floor:.3e} within bar {bar:g} in the window's input state")}

    def _eval(pf: dict) -> dict:
        h = pf["h"]
        jp = float(jf(r.nudged(d, h)))
        jm = float(jf(r.nudged(d, -h)))
        D = pf["D"]
        p_plus, p_minus, q = pf["p_plus"], pf["p_minus"], pf["q"]
        finite = math.isfinite(jp) and math.isfinite(jm) and math.isfinite(j0_cmp)
        if not finite:
            return {"h": h, "J_plus": _json_num(jp), "J_minus": _json_num(jm),
                    "dJ_plus": None, "dJ_minus": None, "p_plus": p_plus, "p_minus": p_minus,
                    "D": D, "q": q, "centred": None, "ratio": None, "asymmetry": None,
                    "interval": None, "state_digest": pf["state_digest"], "resolved": False}
        djp, djm = jp - j0_cmp, jm - j0_cmp
        ratio = (djp - djm) / (2.0 * D)
        asym = abs((djp - p_plus) + (djm - p_minus)) / (2.0 * abs(D))
        ok_fin = math.isfinite(ratio) and math.isfinite(asym)
        return {"h": h, "J_plus": _json_num(jp), "J_minus": _json_num(jm),
                "dJ_plus": _json_num(djp), "dJ_minus": _json_num(djm),
                "p_plus": p_plus, "p_minus": p_minus, "D": D, "q": q,
                "centred": _json_num((jp - jm) / (2.0 * h)),
                "ratio": _json_num(ratio), "asymmetry": _json_num(asym),
                "interval": ([_json_num(ratio - q), _json_num(ratio + q)] if ok_fin else None),
                "state_digest": pf["state_digest"], "resolved": bool(ok_fin)}

    seen_digs = {pf1["state_digest"]}
    seen_idx = {k1}
    rows = [_eval(pf1)]
    if pf2 is not None:
        seen_digs.add(pf2["state_digest"])
        seen_idx.add(k2)
        rows.append(_eval(pf2))
    doc = V.directional_field_verdict(rows, bar)
    # On ambiguity after two sizes, try a third distinct resolved size on the strict sqrt(10) grid
    # (prefer next finer size max(seen_idx)+1, else remaining coarser grid points toward H).
    if doc["verdict"] == V.NOT_JUDGEABLE and len(rows) == 2:
        k_finest = max(seen_idx)
        k_coarsest = min(seen_idx)
        k3, pf3 = _next_distinct(grid, [k_finest + 1] + list(range(k_coarsest - 1, -1, -1)), seen_digs, seen_idx)
        if pf3 is not None:
            rows.append(_eval(pf3))
            doc = V.directional_field_verdict(rows, bar)
    said = {}
    if reached:
        said = {"reach": {"first_size": H, "cap": float(reach), "peak_step": FIELD_STEP * size * max(
            float(row["h"]) for row in rows)}}
        doc = {**doc, "reason": f"{doc['reason']}; fewer than two sizes up to h={H:g} resolve {name} above the noise "
                                f"floor {floor:.3e}, so larger ones were read (at most {said['reach']['peak_step']:.3g} "
                                "at the field's peak)"}
        if doc["verdict"] == V.FAIL:
            doc = {**doc, "verdict": V.NOT_JUDGEABLE,
                   "reason": f"{doc['reason']}; a forward that bends at these sizes reads the same, and no smaller size "
                             "is resolved to tell it from a wrong derivative"}
    return {
        "verdict": doc["verdict"], "checked": True, "reason": doc["reason"], **said,
        "mode": "directional", "rows": rows, "judged_sizes": doc.get("judged_sizes", []),
        **({"agreement": doc["agreement"]} if "agreement" in doc else {}),
        "noise_floor": _json_num(floor), "h_star": _json_num(h_star), "bar": bar,
        "direction": f"the field itself, {FIELD_STEP:.4g} of the variable's rms at its peak",
    }


def sensitivity_field_checks(r, args, fields: dict, g: dict, jf, j0_cmp: float, seed: dict, xN_cmp: dict,
                             b: dict) -> dict:
    """Every sensitivity field but dJ_dtheta_m:
    - Validates and checks the actual exported f32 payload in ``fields[name][0]`` (so exporter-boundary spoils,
      f32 overflows, or underflows to zero can never pass).
    - By default: checked independently along its own direction using two distinct represented resolved sizes on
      the sqrt(10) grid through h_f* (plus a third resolved grid size on ambiguity).
    - With --check-all or --proof (--proof implies --check-all): each field runs its own full centred ladder.
    - A zero reported gradient is never silently dropped: a two-size deterministic probe checks for a steady
      first-order contradiction (FAIL) and otherwise marks the field NOT JUDGEABLE."""
    out = {}
    proof = bool(getattr(args, "proof", False))
    full_ladders = bool(getattr(args, "check_all", False)) or proof
    cprec = "f64" if r.check_precision == "f64" else r.precision
    floor = V.noise_floor(seed, xN_cmp, cprec)
    secondary_names = [f for f in EXPECTED_SENSITIVITY_FIELDS if f != "dJ_dtheta_m"]
    for extra in fields:
        if extra != "dJ_dtheta_m" and extra not in secondary_names:
            secondary_names.append(extra)
    for name in secondary_names:
        if name not in FIELD_OF:
            doc = {"verdict": V.FAIL, "checked": True, "rows": [],
                   "reason": f"unexpected exported field {name!r} has no registered state mapping"}
            out[name] = doc
            print(f"woof hex sensitivity: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}",
                  flush=True)
            continue
        where = FIELD_OF[name]
        t, err_doc = _validate_exported_payload(name, where, g, fields)
        if err_doc is not None:
            out[name] = {**err_doc, "payload_refused": True}
            print(f"woof hex sensitivity: gfs_v17 check of {name} itself: {err_doc['verdict']}: {err_doc['reason']}",
                  flush=True)
            continue
        if not full_ladders:
            doc = check_secondary_field(r, name, where, t, jf, j0_cmp, seed, xN_cmp,
                                        b["taylor_best_err"], b["taylor_h"][0], reach=FIELD_REACH)
            out[name] = doc
            print(f"woof hex sensitivity: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}",
                  flush=True)
            continue
        peak = float(np.max(np.abs(t))) if t.size else 0.0
        if peak == 0.0:
            doc = _zero_gradient_probe(r, name, where, jf, j0_cmp, floor, b["taylor_h"][0])
            out[name] = doc
            print(f"woof hex sensitivity: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}",
                  flush=True)
            continue
        size = _scaled_rms(_part(r.x0, where))
        if size is None or size == 0.0:
            doc = {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [],
                   "reason": f"input field for {name} is zero everywhere (or non-finite): field-scaled direction is zero"}
            out[name] = doc
            print(f"woof hex sensitivity: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}",
                  flush=True)
            continue
        part = (t / peak) * (FIELD_STEP * size)
        d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
        d.update(_seed_on(r.x0, where, part))
        gf = _seed_on(r.x0, where, t)                  # the exported field alone, on its state variable
        slope = vdot(d, gf)
        if not (slope != 0.0 and math.isfinite(slope)):
            doc = {"verdict": V.NOT_JUDGEABLE, "checked": True, "rows": [],
                   "reason": f"computed directional slope for {name} underflowed or overflowed ({slope!r}): not judgeable"}
            out[name] = doc
            print(f"woof hex sensitivity: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}",
                  flush=True)
            continue
        how = "--proof" if proof and not getattr(args, "check_all", False) else "--check-all"
        print(f"woof hex sensitivity: gfs_v17 check of {name} itself ({how}): along the field, "
              f"{FIELD_STEP * size:.3e} at its peak at h 1", flush=True)
        first = float(b["taylor_h"][0])
        top = field_ladder_top(slope, floor, b["taylor_best_err"], first)
        doc = ladder(r, args, lambda h, d=d: jf(r.nudged(d, h)), j0_cmp, slope, seed, xN_cmp, b["taylor_best_err"],
                     top, realised=realised_change(r, d, gf))
        if top > first and doc["verdict"] == V.FAIL and not getattr(args, "taylor", None):
            doc = {**doc, "verdict": V.NOT_JUDGEABLE,
                   "reason": f"{doc['reason']}; under a decade of sizes up to h={first:g} is resolved above the noise "
                             f"floor, so the ladder began at h={top:g}, where a forward that bends reads the same as a "
                             "wrong derivative"}
        out[name] = {"verdict": doc["verdict"], "checked": True, "reason": doc["reason"], "ladder": doc,
                     "mode": "ladder", "direction": f"the field itself, {FIELD_STEP:.4g} of the variable's rms at its peak"}
        print(f"woof hex sensitivity: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}",
              flush=True)
    return out


def one_direction(r, fields: dict) -> dict:
    """The one direction of ``sensitivity --check one``: every exported field moved along its own gradient at once, so
    each adds to the predicted change and none can cancel another's part. {"d", "g", "slope", "shares", "scales"}."""
    rho0 = np.asarray(r.x0["rho"], np.float64)
    d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
    g = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
    parts = {}
    for name, entry in fields.items():
        where = "theta_m" if name == "dJ_dtheta_m" else FIELD_OF.get(name)
        t = np.asarray(entry[0], np.float64)
        peak = float(np.max(np.abs(t))) if t.size else 0.0
        if where is None or not (peak > 0.0 and math.isfinite(peak)):
            continue
        if where == "theta_m":
            key, i, grad, step = "rho_theta", None, t / rho0, rho0 * (t / peak)
        else:
            size = _scaled_rms(_part(r.x0, where))
            if not size:
                continue
            key, i = where
            grad, step = t, (t / peak) * (FIELD_STEP * size)
        slope = float(np.sum(grad * step))
        if slope > 0.0 and math.isfinite(slope):
            parts[name] = (key, i, grad, step, slope)
    if not parts:
        return {"d": d, "g": g, "slope": 0.0, "shares": {}, "scales": {}}
    lead = parts.get("dJ_dtheta_m")
    others = [n for n in parts if n != "dJ_dtheta_m"]
    want = (lead[4] * (1.0 - ONE_CHECK_TEMPERATURE_SHARE) / ONE_CHECK_TEMPERATURE_SHARE / len(others)
            if lead is not None and others else None)
    scales = {n: 1.0 if n == "dJ_dtheta_m" or want is None else min(1.0, want / parts[n][4]) for n in parts}
    total = sum(scales[n] * parts[n][4] for n in parts)
    for n, (key, i, grad, step, _) in parts.items():
        if i is None:
            d[key] += scales[n] * step
            g[key] += grad
        else:
            d[key][i] += scales[n] * step
            g[key][i] += grad
    return {"d": d, "g": g, "slope": total, "scales": scales,
            "shares": {n: scales[n] * parts[n][4] / total for n in parts}}


def _read_sizes(r, way: dict, sizes, jf, j0_cmp: float, floor: float, bar: float, what: str, until=None,
                held: bool = False) -> list[dict]:
    """The centred readings of one direction at ``sizes``, two forward runs each: dJ up and down, the gradient's own
    prediction along the step the start really took, their ratio and their asymmetry. ``until(rows)`` true ends it early.
    ``held``: the runs take the unmoved run's switches (:func:`_in_binary64`). A microphysics column that cannot follow them
    takes its own and is counted in the size's row (``own_switches``); a forward that stops all the same leaves that size
    unread, not the door."""
    rows: list[dict] = []
    switches = r.__dict__.get("_held_comparison", {}).get("switches") if held else None
    for h in sizes:
        pf = _preflight_step(r, way["d"], way["g"], h, floor, bar)
        if not pf["admissible"]:
            rows.append({"h": h, "resolved": False, "q": pf.get("q"), "ratio": None, "asymmetry": None})
        else:
            own = getattr(switches, "own", 0)
            try:
                up = float(jf(r.nudged(way["d"], h))) - j0_cmp
                down = float(jf(r.nudged(way["d"], -h))) - j0_cmp
            except FloatingPointError as stop:
                if not held:
                    raise
                print(f"woof hex {r.door}: {what} h={h:g}: not read, the forward with its switches held stopped: {stop}",
                      flush=True)
                rows.append({"h": h, "resolved": False, "q": pf["q"], "ratio": None, "asymmetry": None, "stopped": str(stop)})
                continue
            p_plus, p_minus, D = pf["p_plus"], pf["p_minus"], pf["D"]
            ratio = (up - down) / (2.0 * D)
            asym = abs((up - p_plus) + (down - p_minus)) / (2.0 * abs(D))
            rows.append({"h": h, "dJ_plus": _json_num(up), "dJ_minus": _json_num(down), "D": D, "q": pf["q"],
                         "ratio": _json_num(ratio), "asymmetry": _json_num(asym),
                         "resolved": math.isfinite(ratio) and math.isfinite(asym)})
            own = getattr(switches, "own", 0) - own
            if own:
                rows[-1]["own_switches"] = own
            print(f"woof hex {r.door}: {what} h={h:g}: dJ(+h)={up:.6e} dJ(-h)={down:.6e} predicted={D:.6e} "
                  f"ratio={ratio:.6f} asymmetry={asym:.4f}"
                  + (f"; {own} microphysics columns could not follow the held switches and took their own" if own else ""),
                  flush=True)
        if until is not None and until(rows):
            break
    return rows


@contextmanager
def _in_binary64(r):
    """The comparison forwards in binary64 whatever --check-precision says, with the radiation's cloud sub-columns and the
    microphysics' switches held as the first of them had them (f64_comparison.HeldCloudDraw, HeldSwitches), and the run's own
    word and base back afterwards. Every use in one run shares them and the base run made with them."""
    from .f64_comparison import HeldCloudDraw, HeldSwitches
    kept = r.check_precision, getattr(r, "_f64_xN", None), getattr(r, "f64_parity", None)
    held = r.__dict__.setdefault("_held_comparison", {"draw": HeldCloudDraw(), "switches": HeldSwitches(),
                                                      "base": (None, None)})
    r.check_precision = "f64"
    r._f64_xN, r.f64_parity = held["base"]
    try:
        with held["draw"].kept(), held["switches"].kept():
            yield
    finally:
        held["base"] = r._f64_xN, r.f64_parity
        r.check_precision, r._f64_xN, r.f64_parity = kept


def derivative_right(r, fields: dict, jf, j0: float, xN: dict, seed: dict, bar: float) -> dict:
    """The first verdict: is the derivative right? The gradient against the window's own forward along
    :func:`one_direction`, in binary64 at :data:`RIGHT_SIZES` (a base run and four forward runs, six when two sizes do not
    decide). A field with too small a share of the change is named as not reached."""
    way = one_direction(r, fields)
    shares = way["shares"]
    low = [n for n in fields if shares.get(n, 0.0) < ONE_CHECK_LEAST_SHARE]
    doc = {"verdict": V.NOT_JUDGEABLE, "rows": [], "shares": shares, "scales": way["scales"], "not_reached": low, "bar": bar,
           "mode": "one direction", "forward_runs": 0, "precision": "f64",
           "direction": (f"every field along its own gradient at once, {100 * ONE_CHECK_TEMPERATURE_SHARE:g} % of the "
                         "predicted change from the temperature, 1 K at its peak at h 1")}
    if not way["slope"] > 0.0:
        return {**doc, "reason": "the gradient is zero along every field it exports"}
    with _in_binary64(r):
        j0_cmp, xN_cmp = r.check_base(jf, j0, xN)
        refusal = parity_refusal(r)
        if refusal:
            return {**doc, "reason": refusal}
        floor = V.noise_floor(seed, xN_cmp, "f64")
        print(f"woof hex {r.door}: gfs_v17 check, is the derivative right: one direction over every field, in binary64 at "
              f"{RIGHT_SIZES[0]:g} K and below ({2 * (len(RIGHT_SIZES) - 1)} forward runs of the window, {2 * len(RIGHT_SIZES)} "
              "if they do not decide); share of the predicted change: "
              + ", ".join(f"{n} {100 * s:.1f} %" for n, s in shares.items()) + f"; noise floor {floor:.3e}", flush=True)
        rows = _read_sizes(r, way, RIGHT_SIZES, jf, j0_cmp, floor, bar, "right?", held=True,
                           until=lambda seen: len(seen) > 1
                           and V.one_direction_verdict(seen, bar)["verdict"] != V.NOT_JUDGEABLE)
    doc.update(V.one_direction_verdict(rows, bar))
    return {**doc, "noise_floor": _json_num(floor), "forward_runs": 2 * sum(1 for x in rows if x.get("ratio") is not None)}


DAMPED_REASON = ("the gradient is damped: it leaves out " + "; ".join(DAMPED_LEAVES_OUT) + ", so it is not the model's exact "
                 "derivative, and how the model answers a change is what judges it")


def damped_reading(r, fields: dict, bar: float) -> dict:
    """The first verdict of a damped gradient (:func:`stabilised`): not asked. It is the derivative of the model with its
    steepest moist terms held or damped, so at small sizes it differs from the forward by what the damping takes out, and only
    how the forward answers an edit (:func:`reach_check`) can say whether it is of use. THE BREAKAGE THIS PREVENTS: a window
    short enough for the small sizes to be read would call every damped gradient wrong and refuse it."""
    way = one_direction(r, fields)
    return {"verdict": V.NOT_JUDGEABLE, "damped": True, "rows": [], "shares": way["shares"], "scales": way["scales"], "bar": bar,
            "not_reached": [n for n in fields if n != "dJ_dtheta_m"], "mode": "damped", "forward_runs": 0, "precision": None,
            "direction": "the temperature gradient's own pattern, 1 K at its peak",
            "reason": DAMPED_REASON}


def multipliers_right(r, names: list, slope: float, jf, j0: float, xN: dict, seed: dict, bar: float) -> dict:
    """Is the derivative right, for the multipliers ``names`` moved together (one name: that one alone)? The gradient's ``slope``
    against the window's own forward at 1 +/- h for h in :data:`MULTIPLIER_RIGHT_SIZES`, in binary64 with the model's switches
    held (:func:`_in_binary64`): four forward runs, six when two sizes do not decide, and a base run the door's readings share."""
    what = f"alpha_{names[0]}" if len(names) == 1 else "the judged multipliers together"
    doc = {"verdict": V.NOT_JUDGEABLE, "rows": [], "bar": bar, "precision": "f64", "mode": "small sizes", "multipliers": list(names)}
    if not slope:
        return {**doc, "reason": f"{what}: the gradient is zero, so no ratio checks it"}
    rows: list[dict] = []
    with _in_binary64(r):
        j0_cmp, xN_cmp = r.check_base(jf, j0, xN, cache_step0_phase1=True)
        refusal = parity_refusal(r)
        if refusal:
            return {**doc, "reason": refusal}
        floor = V.noise_floor(seed, xN_cmp, "f64")
        only = names[0] if len(names) == 1 else None if set(names) == set(PARAMS) else names
        for h in MULTIPLIER_RIGHT_SIZES:
            row = {"h": h, "predicted": h * slope, "q": floor / abs(h * slope), "ratio": None, "asymmetry": None, "resolved": False}
            rows.append(row)
            try:
                up, down = (float(jf(_forward_scaled(r, 1.0 + s * h, only=only))) - j0_cmp for s in (1, -1))
            except FloatingPointError as stop:
                row["stopped"] = str(stop)
                print(f"woof hex {r.door}: right? {what} at 1+/-{h:g}: not read, the forward with its switches held stopped: {stop}",
                      flush=True)
                continue
            ratio, uneven = (up - down) / (2.0 * h * slope), abs(up + down) / abs(2.0 * h * slope)
            row.update({"dJ_plus": _json_num(up), "dJ_minus": _json_num(down), "centred": _json_num((up - down) / (2.0 * h)),
                        "ratio": _json_num(ratio), "asymmetry": _json_num(uneven),
                        "resolved": math.isfinite(ratio) and math.isfinite(uneven)})
            print(f"woof hex {r.door}: right? {what} at 1+/-{h:g}: dJ(+h)={up:.6e} dJ(-h)={down:.6e} predicted={h * slope:.6e} "
                  f"ratio={ratio:.6f} asymmetry={uneven:.4f}", flush=True)
            if len(rows) > 1 and V.one_direction_verdict(rows, bar, what)["verdict"] != V.NOT_JUDGEABLE:
                break
    doc.update(V.one_direction_verdict(rows, bar, f"{what} in binary64"))
    return {**doc, "noise_floor": _json_num(floor), "forward_runs": 2 * sum(1 for x in rows if x.get("ratio") is not None)}


def temperature_direction(r, theta: np.ndarray) -> dict:
    """The temperature gradient's own pattern, 1 K at its peak at h 1, the other fields held: {"d", "g", "slope"}."""
    th, rho0 = np.asarray(theta, np.float64), np.asarray(r.x0["rho"], np.float64)
    peak = float(np.max(np.abs(th))) if th.size else 0.0
    d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
    if peak > 0.0 and math.isfinite(peak):
        d["rho_theta"] = rho0 * (th / peak)
    g = {"rho_theta": th / rho0}
    return {"d": d, "g": g, "slope": float(np.sum(d["rho_theta"] * g["rho_theta"]))}


def reach_check(r, theta: np.ndarray, jf, j0_cmp: float, xN_cmp: dict, seed: dict, bar: float) -> dict:
    """The second verdict: how far does it hold? The forward against the temperature gradient's prediction at
    :data:`REACH_SIZES` (four forward runs), as the share a 1 K edit gets (gfs_v17_verdict.reach)."""
    way = temperature_direction(r, theta)
    if not way["slope"] > 0.0:
        return V.reach([])
    floor = V.noise_floor(seed, xN_cmp, "f64" if r.check_precision == "f64" else r.precision)
    print(f"woof hex {r.door}: gfs_v17 check, how far it holds: the temperature gradient's own pattern at "
          f"{' and '.join(f'{h:.3g}' for h in REACH_SIZES)} K ({2 * len(REACH_SIZES)} forward runs)", flush=True)
    return V.reach(_read_sizes(r, way, REACH_SIZES, jf, j0_cmp, floor, bar, "holds?"))


def reach_without_bends(r, theta: np.ndarray, atend: dict, far: dict, jf, j0_cmp: float, xN_cmp: dict, seed: dict,
                        bar: float) -> dict:
    """The reach with what bends named (gfs_v17_bends): the few columns that carry most of the first step's miss, and the
    share a 1 K edit gets with them left out (four runs of one step, and two of the window when the columns are few)."""
    way = temperature_direction(r, theta)
    try:
        where = BE.where_it_bends(r, way, atend, _in_binary64)
    except FloatingPointError as stop:
        print(f"woof hex {r.door}: where the model bends was not read, the forward with its switches held stopped: {stop}",
              flush=True)
        return far
    if where["columns"]:
        d = BE.without_columns(way["d"], where["columns"])
        slope = vdot(d, way["g"])
        where["their_part_of_the_prediction"] = 1.0 - slope / way["slope"]
        floor = V.noise_floor(seed, xN_cmp, "f64" if r.check_precision == "f64" else r.precision)
        row = _read_sizes(r, {"d": d, "g": way["g"], "slope": slope}, REACH_SIZES[:1], jf, j0_cmp, floor, bar,
                          f"holds without {len(where['columns']):,} columns?")[0]
        where["share_without"], where["asymmetry_without"] = row.get("ratio"), row.get("asymmetry")
    return V.reach(far.get("rows") or [], where=where)


def two_verdicts(right: dict, far: dict, bar: float) -> str:
    """The door's one word from the two: wrong as the first says; not judged by the first, HOLDS where the forward follows the
    gradient at the size of an edit (gfs_v17_verdict.holds), else unjudged; right and holding at the size of an edit within the
    bar, AGREES TO FIRST ORDER; right and not holding there, RIGHT, with its reach beside it."""
    if right["verdict"] == V.NOT_JUDGEABLE and (right.get("rows") or right.get("damped")) and V.holds(far):
        return V.HOLDS
    if right["verdict"] != V.AGREES:
        return right["verdict"]
    share = far.get("share")
    return V.AGREES if share is not None and abs(share - 1.0) <= bar else V.RIGHT


def one_direction_fields(one: dict, expected: list) -> dict:
    """Each field's entry in the receipt after ``--check one``: the direction's verdict for the fields it reached; a
    field it did not reach has none, so it is written apart as unchecked."""
    missed = set(one["not_reached"]) | {f for f in expected if f not in one["shares"]}
    return {f: ({"verdict": None, "checked": False, "mode": "one direction",
                 "reason": ("the damped reverse gives the temperature gradient alone; no check reads this field"
                            if one.get("mode") == "damped" else
                            f"{100 * one['shares'].get(f, 0.0):.1f} % of the one direction's change is this field's, under "
                            f"{100 * ONE_CHECK_LEAST_SHARE:g} %; the full check (no --check one) judges it on its own")}
                if f in missed else
                {"verdict": one["verdict"], "checked": True, "mode": "one direction", "share": one["shares"][f],
                 "reason": one["reason"]}) for f in expected}


def held_at_an_edit(checks: dict, small: dict | None, far: dict | None) -> dict:
    """``checks`` with the temperature gradient's entry read at the size of an edit (HOLDS) where its ``small`` sizes could not
    judge it (:func:`derivative_right`) and the forward follows it there (gfs_v17_verdict.holds); as they are otherwise."""
    if not small or small["verdict"] != V.NOT_JUDGEABLE or not (small.get("rows") or small.get("damped")) or not V.holds(far):
        return checks
    was = checks.get("dJ_dtheta_m") or {}
    return {**checks, "dJ_dtheta_m": {**was, "verdict": V.HOLDS, "checked": True, "at_its_own_sizes": was.get("verdict"),
                                      "reason": f"{far['words']}; {unjudged_said(small)}"}}


def unjudged_said(small: dict) -> str:
    if small.get("damped"):
        return small["reason"]
    return (f"whether it is the exact derivative could not be judged at {RIGHT_SIZES[0]:g} K and below, where the model's own "
            f"switches move the measure ({small['reason']})")


def _judged_fields(fields: dict) -> dict:
    return {f: fields[f] for f in EXPECTED_SENSITIVITY_FIELDS if f in fields}


def settle_at_small_sizes(checks: dict, judge, names: list) -> tuple[dict, dict]:
    """The full check's fields that failed or could not be judged, each judged again alone by ``judge(name)``
    (:func:`derivative_right`): one whose derivative is right there reads RIGHT, every other keeps its own reading.
    Stops at the first found wrong, as the gradient is then refused whatever the rest read. A field whose exported
    array is not the gradient's (missing, misshapen, not finite) is refused as it stands. (checks, readings)"""
    out, read = dict(checks), {}
    if any(c.get("payload_refused") for c in checks.values()):
        return out, read
    for name in names:
        held = checks.get(name) or {}
        if held.get("verdict") not in (V.FAIL, V.NOT_JUDGEABLE):
            continue
        read[name] = judge(name)
        if read[name]["verdict"] == V.FAIL:
            break
        if read[name]["verdict"] != V.AGREES:
            continue
        out[name] = {**held, "verdict": V.RIGHT, "at_its_own_sizes": held["verdict"],
                     "reason": f"{read[name]['reason']}; at its own sizes: {held.get('reason')}"}
    return out, read


def small_sizes_said(settled: dict | None, verdict: str) -> list[str]:
    """What the small sizes said of each field that went to them, the fields one reason holds for named together."""
    same: dict[str, list[str]] = {}
    for name, doc in (settled or {}).items():
        why = (unjudged_said(doc) if verdict == V.HOLDS and name == LEAD_FIELD else f"at small sizes: {doc['reason']}")
        same.setdefault(why, []).append(name)
    return [f"{', '.join(names)} {why}" if why.startswith("at small") else why for why, names in same.items()]


def _sensitivity(r: Run, args) -> int:
    from .. import ad_doors as D
    b = bars()
    metric = getattr(args, "metric", None) or "theta_m"
    w, where, levels = region_weights(r, args, "sensitivity")
    xN = r.forward()
    jf = _jfun(metric, w, levels, r.column)
    j0 = jf(xN)
    seed = metric_seed(xN, metric, w, levels, r.column)
    with BE.first_tendency_adjoint(r) as first:
        g = r.adjoint(seed)
    fields = _sensitivity_fields(r, r.x0, g)
    # Validate and check the actual exported f32 dJ_dtheta_m payload (rho held) BEFORE map rendering so malformed
    # shapes never abort with AxisError before canonical cleanup and failure receipt writing.
    th_exp, th_err = _validate_exported_payload("dJ_dtheta_m", "theta_m",
                                                {"rho_theta": np.asarray(g["rho_theta"], np.float64) * np.asarray(r.x0["rho"], np.float64),
                                                 "rho": np.ones_like(np.asarray(r.x0["rho"], np.float64))},
                                                fields)
    maps = None
    own_map_pngs: list[Path] = []
    if not getattr(args, "no_map", False) and th_err is None and "dJ_dtheta_m" in fields:
        th = np.asarray(fields["dJ_dtheta_m"][0])
        if th.ndim == 2 and th.shape[0] > 0:
            lev = (int(args.map_level) - 1) if getattr(args, "map_level", None) else int(np.argmax(np.abs(th).sum(axis=1)))
            valid = (r.case["start_time"]).strftime("%Y-%m-%dT%H:%M:%S")
            maps, own_map_pngs = render_own_map(
                r.out, lambda out_dir: D.render_cell_map(
                    out_dir, r.geometry, th[lev], variable="dJ_dtheta_m",
                    title=f"gfs_v17 dJ/dtheta_m, level {lev + 1} ({metric}, {where})", units="J K-1", valid=valid))
    j0_cmp, xN_cmp = r.check_base(jf, j0, xN)
    one = far = settled = None
    if th_err is not None:
        tay = {"verdict": th_err["verdict"], "reason": th_err["reason"], "outcome": None, "rows": []}
    elif getattr(args, "check", "full") == "one" or (stabilised(r) and not getattr(args, "proof", False)):
        # the binary32 forwards first: the binary64 copy of the dynamics goes on the card after them
        far = reach_check(r, th_exp, jf, j0_cmp, xN_cmp, seed, b["taylor_best_err"])
        one = (damped_reading(r, _judged_fields(fields), b["taylor_best_err"]) if stabilised(r) else
               derivative_right(r, _judged_fields(fields), jf, j0, xN, seed, b["taylor_best_err"]))
        tay = {"verdict": one["verdict"], "reason": one["reason"], "outcome": None, "rows": []}
    else:
        peak = float(np.max(np.abs(th_exp))) or 1.0
        rho0 = np.asarray(r.x0["rho"], np.float64)
        d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
        d["rho_theta"] = rho0 * (th_exp / peak)
        g_th_exp = {"rho_theta": th_exp / rho0}
        slope = vdot(d, g_th_exp)
        tay = ladder(r, args, lambda h: jf(r.nudged(d, h)), j0_cmp, slope, seed, xN_cmp, b["taylor_best_err"],
                     b["taylor_h"][0], realised=realised_change(r, d, g_th_exp))
    # Every required exported field is checked independently and aggregated strictly over EXPECTED_SENSITIVITY_FIELDS.
    proof = bool(getattr(args, "proof", False))
    expected_fields = list(EXPECTED_SENSITIVITY_FIELDS)
    for extra in fields:
        if extra not in expected_fields:
            expected_fields.append(extra)
    if one is None:
        checks = {"dJ_dtheta_m": {"verdict": tay["verdict"], "checked": True, "reason": tay["reason"], "mode": "ladder",
                                  "direction": "the field itself, 1 K at its peak (the door's check)"}}
        checks.update(sensitivity_field_checks(r, args, fields, g, jf, j0_cmp, seed, xN_cmp, b))
        fields_verdict, field_passed, field_withheld = V.sensitivity_fields_overall(
            checks, required=expected_fields, proof=proof, lead=LEAD_FIELD,
        )
        verdict = V.overall({"taylor": tay["verdict"], "fields": fields_verdict})
        if th_err is None:
            far = V.reach(tay.get("rows") or [])
        if field_withheld and th_err is None and not proof:
            # sizes of 0.001 to 1 K in binary32 cannot tell a wrong derivative from a right one of a forward that bends
            # there, so the small sizes decide before the gradient is called wrong
            checks, settled = settle_at_small_sizes(
                checks, lambda f: derivative_right(r, {f: fields[f]}, jf, j0, xN, seed, b["taylor_best_err"]), list(fields))
            checks = held_at_an_edit(checks, settled.get("dJ_dtheta_m"), far)
            fields_verdict, field_passed, field_withheld = V.sensitivity_fields_overall(
                checks, required=expected_fields, lead=LEAD_FIELD)
            verdict = V.overall({"fields": fields_verdict})
    else:
        checks = one_direction_fields(one, expected_fields)
        verdict = two_verdicts(one, far or {}, b["taylor_best_err"])
        if verdict == V.HOLDS:
            checks = held_at_an_edit(checks, one, far)
        field_passed = [f for f, c in checks.items() if V.is_offered(c["verdict"])]
        field_withheld = [f for f in expected_fields if f not in field_passed]
    if verdict in (V.RIGHT, V.HOLDS) and far and first:
        far = reach_without_bends(r, th_exp, first, far, jf, j0_cmp, xN_cmp, seed, b["taylor_best_err"])
    attrs = {"suite": SUITE, "mesh": r.mesh["mesh"], "metric": metric, "region": where, "steps": r.steps,
             "dt_s": r.dt, **({"damped_reverse_leaves_out": "; ".join(DAMPED_LEAVES_OUT)} if stabilised(r) else {})}
    coords = D.mesh_coordinates(r.geometry)
    canon_nc = r.out / "sensitivity.nc"
    if one is None:
        V.print_rows("sensitivity", tay, " K")
        line = V.line("sensitivity", verdict, [*withheld_by(verdict, tay["verdict"], field_withheld),
                                               *([f"for {', '.join(field_passed)}; not judged, so written apart and not offered: "
                                                  f"{', '.join(field_withheld)}"]
                                                 if V.is_offered(verdict) and field_withheld else []),
                                               f"gradient against the forward from x0 +/- h d: {tay['reason']}",
                                               *small_sizes_said(settled, verdict),
                                               *([far["words"]] if far and verdict != V.FAIL else []),
                                               fields_said(checks)])
    else:
        line = V.line("sensitivity", verdict, [f"gradient against the forward from x0 +/- h d: {tay['reason']}"
                                               if verdict != V.HOLDS else unjudged_said(one),
                                               "share of the change: " + (", ".join(
                                                   f"{f} {100 * s:.1f} %" for f, s in one["shares"].items()) or "none"),
                                               *([f"not reached by it: {', '.join(one['not_reached'])}"] if one["not_reached"] else []),
                                               *([far["words"]] if far and verdict != V.FAIL else [])])
    print(line, flush=True)
    def _writable_fields(subset: dict) -> dict:
        valid = {}
        for fname, entry in subset.items():
            if not (isinstance(entry, (tuple, list)) and len(entry) == 4):
                continue
            arr = np.asarray(entry[0])
            if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
                continue
            valid[fname] = entry
        return valid

    # Atomic serialized publication: lock out_dir across NetCDF publish/cleanup and receipt.json write so
    # concurrent runs never leave a PASS receipt pointing to a deleted sensitivity.nc; diagnostic write errors
    # on a failing run are captured so canonical cleanup and the failure receipt ALWAYS complete.
    def offered_attrs(names: list) -> dict:
        apart = [f for f in expected_fields if f not in names]
        word = lambda f: (checks.get(f) or {}).get("verdict") or "not checked"
        return {**attrs, "checked": "each field here by its own check: " + ", ".join(f"{f} {word(f)}" for f in names),
                **({"not_in_this_file": "not judged: " + ", ".join(f"{f} {word(f)}" for f in apart)} if apart else {})}

    with _publish_lock(r.out):
        diag_error = passed_nc = None
        if verdict in V.OFFERED:
            offered_out = [f for f in field_passed if f in fields]
            withheld_out = [f for f in expected_fields if f not in offered_out]
            keep = {f: fields[f] for f in offered_out}
            if keep:
                _write_mesh_atomic(canon_nc, keep, offered_attrs(offered_out), coords)
                passed_nc = str(canon_nc)
            nc_out = str(canon_nc) if keep else None
            out_of = {f: fields[f] for f in fields if f not in keep}
            unchecked = write_unchecked(r, "sensitivity", out_of, checks, attrs)
            map_out = [str(p) for p in own_map_pngs]
        else:
            if canon_nc.exists():
                canon_nc.unlink(missing_ok=True)
            # the temperature's check could not judge it: a field whose own check passed still goes under its own name
            passed = ({} if verdict != V.NOT_JUDGEABLE or proof or one is not None else
                      _writable_fields({f: fields[f] for f in field_passed if f in fields}))
            if passed:
                _write_mesh_atomic(canon_nc, passed, offered_attrs(list(passed)), coords)
                passed_nc = str(canon_nc)
            offered_out = list(passed)
            withheld_out = [f for f in expected_fields if f not in passed]
            mark = V.MARK[verdict]
            diag_path = r.out / f"sensitivity.{mark}.nc"
            keep = _writable_fields({f: fields[f] for f in kept_fields(checks, field_passed, verdict)
                                     if f in fields and f not in passed})
            nc_out = None
            if keep:
                try:
                    _write_mesh_atomic(diag_path, keep, {**attrs, "checked": f"no: overall verdict {verdict}; of each field: "
                                                         + ", ".join(f"{f} {checks[f]['verdict']}" for f in keep)}, coords)
                    nc_out = str(diag_path)
                except Exception as exc:
                    diag_error = f"{type(exc).__name__}: {exc}"
            out_of = _writable_fields({f: fields[f] for f in fields if f not in keep and f not in passed})
            try:
                unchecked = write_unchecked(r, "sensitivity", out_of, checks, attrs)
            except Exception as exc:
                unchecked = None
                diag_error = diag_error or f"{type(exc).__name__}: {exc}"
            try:
                map_out = withhold("sensitivity", verdict, own_map_pngs)
            except Exception as exc:
                map_out = []
                diag_error = diag_error or f"{type(exc).__name__}: {exc}"
        r.receipt({"metric": {"name": metric, "region": where, "levels": _levels_meta(metric, levels), "J": _json_num(j0)},
                   "outputs": {"sensitivity": nc_out, "fields": list(keep), "offered": offered_out, "passed": passed_nc,
                               "withheld": withheld_out, "field_passed": field_passed,
                               "unchecked": unchecked, "map": maps, "map_files": map_out,
                               **({"diagnostic_write_error": diag_error} if diag_error else {})},
                   "check": {"verdict": verdict, "pass": verdict == V.PASS and not withheld_out, "offered": verdict in V.OFFERED,
                             "line": line, "taylor": tay,
                             "fields": checks, "offered_fields": offered_out, "withheld_fields": withheld_out,
                             "field_passed": field_passed, "bars": _bars_doc(b),
                             "direction": "the gradient's own theta part, 1 K at its peak" if one is None else one["direction"],
                             **({"one_direction": one} if one else {}), **({"small_sizes": settled} if settled else {}),
                             **({"reach": far} if far and verdict != V.FAIL else {})},
                   "exit": V.EXIT[verdict]})
    print(f"woof hex sensitivity: J = {j0:.6f} {METRICS[metric][1]} ({METRICS[metric][0]}, {where}); fields "
          f"{nc_out}", flush=True)
    print(in_plain_words(checks, offered_out, verdict, {"offered": passed_nc, "kept": None if nc_out == passed_nc else nc_out,
                                                        "unchecked": unchecked, "maps": map_out}, proof, far), flush=True)
    return V.EXIT[verdict]


def _param_grad(r: Run, args) -> int:
    """dJ/d(alpha_f) for one multiplier alpha_f on each tendency the physics hands the dynamics (alpha = 1 is the
    forecast): sum over steps of the adjoint of that tendency (the dynamics' reverse) times the tendency.

    A multiplier those sizes cannot judge is read again at 1 +/- 1e-6 and 1e-7 in binary64 with the model's switches held
    (:func:`multipliers_right`), and the offered ones are read so together. Where that cannot judge it either, it is offered if
    the forward follows it at 1 +/- 0.3 and 0.1, up and down (woof.hex.ad.gfs_v17_verdict.multiplier_settled). With --proof,
    --branch-judge or --check-precision f64 the checks are the ones before: three sizes alone and the centred ladder together.

    A damped gradient (:func:`stabilised`) is not the exact derivative: it is read only at 1 +/- 0.3 and 0.1, as a change someone
    makes, and the offered ones together at 0.1 (multiplier_holds).

    With --branch-judge (experimental, off by default) each comparison forward also records its discrete branch
    choices (woof.hex.ad.gfs_v17_branches); a multiplier whose +h and -h forwards switch branches in some columns is
    also judged on the columns that did not switch (woof.hex.ad.gfs_v17_verdict.branch_judged_multiplier), the
    set-aside columns named, at most 5 per cent of the region; without the word nothing here changes."""
    b = bars()
    metric = getattr(args, "metric", None) or "theta_m"
    w, where, levels = region_weights(r, args, "param-grad")
    xN = r.forward()
    jf = _jfun(metric, w, levels, r.column)
    j0 = jf(xN)

    def _param_grads_for_seed(seed_in: dict) -> dict[str, float]:
        out_g = {f: 0.0 for f in PARAMS}
        win = r.window
        orig = win.physics_op.ad_step

        def ad_step(k, atend, a_pool, dt):
            for f in PARAMS:
                key = "d" + f
                if key in atend and f in win.ext_tables[k]:
                    out_g[f] += tendency_dot(atend[key], win.ext_tables[k][f])
            return orig(k, atend, a_pool, dt)

        win.physics_op.ad_step = ad_step
        try:
            r.adjoint(seed_in)
        finally:
            win.physics_op.ad_step = orig
        return out_g

    seed = metric_seed(xN, metric, w, levels, r.column)
    grads = _param_grads_for_seed(seed)
    for f in PARAMS:
        print(f"woof hex param-grad: dJ/d(alpha_{f}) = {grads[f]: .6e} {METRICS[metric][1]}", flush=True)
    # the built-in check always runs. First each multiplier that carries a share of the gradient, alone (the largest
    # four), centred at three sizes (the table's 0.3, 0.1 and 0.03; with --proof at 0.03 alone, the rule before):
    # woof.hex.ad.gfs_v17_verdict.multiplier_verdict. THE BREAKAGE THIS PREVENTS: the check moved every multiplier
    # together, so a failure named nothing; and one size could not tell a forward whose own difference moves with
    # the size (the vapour multiplier over two steps: 0.946 at 0.1, 0.906 at 0.03, the gradient right outside 30
    # columns) from a gradient off by a fraction, and printed FAIL for both.
    proof = bool(getattr(args, "proof", False))
    bar = b["taylor_best_err"]
    hs = [b["taylor_h"][3]] if proof else [b["taylor_h"][1], b["taylor_h"][2], b["taylor_h"][3]]
    if r.check_precision == "f64":   # the binary64 comparison forward resolves steps under the binary32 state's
        hs = [1e-4] if proof else [1e-3, 1e-4, 1e-5]
    j0_cmp, xN_cmp = r.check_base(jf, j0, xN, cache_step0_phase1=True)
    refusal = parity_refusal(r)
    check_all = bool(getattr(args, "check_all", False))
    judge = bool(getattr(args, "branch_judge", False)) and w is not None and not refusal
    small = not proof and not getattr(args, "branch_judge", False) and r.check_precision != "f64"   # the reading in binary64
    damped = small and stabilised(r)
    if damped:
        hs = [h for h in hs if h >= V.MULTIPLIER_SIZES_FROM * (1.0 - 1.0e-9)]
    region_cells = norm_w = col0 = _smooth_grads_cached = None
    cprec = "f64" if r.check_precision == "f64" else r.precision
    floor_full = 0.0 if refusal else V.noise_floor(seed, xN_cmp, cprec)
    if judge:
        region_cells, norm_w, col0 = metric_columns(xN_cmp, metric, w, levels, r.column)
        smooth_grad_cache: dict[tuple[int, ...], dict[str, float]] = {}

        def _smooth_grads_cached(changed_cells, smooth_mask):
            seed_sm = metric_seed_masked(seed, region_cells, smooth_mask)
            fl_sm = V.noise_floor(seed_sm, xN_cmp, cprec)
            key = tuple(int(c) for c in changed_cells)
            if key not in smooth_grad_cache:
                smooth_grad_cache[key] = _param_grads_for_seed(seed_sm)
            return smooth_grad_cache[key], fl_sm

        def _val_share(j_set_aside):
            return (j_set_aside / float(j0_cmp)) if (math.isfinite(float(j0_cmp))
                                                      and abs(float(j0_cmp)) > 1.0e-300) else None
    alone = {}
    alone_col_data: dict[str, dict] = {}
    for f in (parameters_to_check_alone(grads, most=len(PARAMS), share=0.0) if check_all
              else parameters_to_check_alone(grads)):
        if refusal:   # no forward against a comparison model that is not the window's
            alone[f] = {"predicted": grads[f], "pass": False, "verdict": V.NOT_JUDGEABLE, "reason": refusal,
                        "rows": []}
            continue
        rows = []
        col_pairs, raw_records, any_recorded = [], [], False
        for h in hs:
            if judge:
                rp, rm = BR.BranchRecord(), BR.BranchRecord()
                ep = _forward_scaled(r, 1.0 + h, only=f, branch_record=rp)
                em = _forward_scaled(r, 1.0 - h, only=f, branch_record=rm)
                jp, jm = jf(ep), jf(em)
                col_pairs.append((h, metric_columns(ep, metric, w, levels, r.column)[2],
                                  metric_columns(em, metric, w, levels, r.column)[2]))
                any_recorded = any_recorded or bool(rp.entries or rm.entries)
                raw_records.append((h, rp, rm))
            else:
                jp = jf(_forward_scaled(r, 1.0 + h, only=f))
                jm = jf(_forward_scaled(r, 1.0 - h, only=f))
            ratio = (jp - jm) / (2.0 * h * grads[f])
            rows.append({"h": h, "dJ_plus": jp - j0_cmp, "dJ_minus": jm - j0_cmp,
                         "centred": (jp - jm) / (2.0 * h), "ratio": ratio})
            print(f"woof hex param-grad: check alpha_{f} alone at 1+/-{h:g}: dJ(+h)={jp - j0_cmp:.6e} "
                  f"dJ(-h)={jm - j0_cmp:.6e} predicted/h={grads[f]:.6e} centred ratio={ratio:.6f}", flush=True)
        if not judge:
            doc = (V.multiplier_holds({"verdict": V.NOT_JUDGEABLE, "rows": rows, "reason": DAMPED_REASON}, grads[f]) if damped else
                   V.multiplier_verdict(rows, bar, proof=proof, floor=floor_full))
            if small and not damped and doc["verdict"] == V.NOT_JUDGEABLE:
                doc = V.multiplier_settled(doc, multipliers_right(r, [f], grads[f], jf, j0, xN, seed, bar), grads[f])
            alone[f] = {**rows[-1], "predicted": grads[f], "pass": doc["verdict"] in V.OFFERED, **doc}
            print(f"woof hex param-grad: alpha_{f} alone: {doc['verdict']}: {doc['reason']}", flush=True)
            continue
        gs_f = grads[f]
        alone_col_data[f] = {"rows": rows, "col_pairs": col_pairs}
        if any_recorded:
            diffs_by_size = [(h_v, BR.diff_records(rp, rm, region_cells) if (rp.entries or rm.entries)
                              else BR.incomplete_diff(region_cells, "missing_size_branch_record"))
                             for h_v, rp, rm in raw_records]
            _, br_sum = V.select_branch_set_aside(diffs_by_size, region_cells)
            alone_col_data[f]["br_sum"] = br_sum
            sm_mask = ~np.asarray(br_sum["changed_local_mask"], dtype=np.bool_)
            w_share = float(np.sum(norm_w[~sm_mask]))
            j_set_aside = float(np.sum(norm_w[~sm_mask] * col0[~sm_mask]))
            if br_sum["changed_count"] == 0:
                fl_sm, sm_rows = V.noise_floor(seed, xN_cmp, cprec), rows
            elif not np.any(sm_mask):
                gs_f, fl_sm, sm_rows = 0.0, 0.0, []
            else:
                gs_all, fl_sm = _smooth_grads_cached(br_sum["changed_cells"], sm_mask)
                gs_f = gs_all[f]
                j0_s = float(np.sum(norm_w[sm_mask] * col0[sm_mask]))
                sm_rows = []
                for h_v, cp_v, cm_v in col_pairs:
                    jp_s = float(np.sum(norm_w[sm_mask] * cp_v[sm_mask]))
                    jm_s = float(np.sum(norm_w[sm_mask] * cm_v[sm_mask]))
                    cen_s = (jp_s - jm_s) / (2.0 * h_v)
                    sm_rows.append({"h": h_v, "dJ_plus": jp_s - j0_s, "dJ_minus": jm_s - j0_s, "centred": cen_s,
                                    "ratio": cen_s / gs_f if gs_f else float("nan")})
            doc = V.branch_judged_multiplier(
                rows, sm_rows, br_sum, measure_weight_share=w_share, deriv_full=grads[f], deriv_smooth=gs_f,
                floor_smooth=fl_sm, bar=bar, proof=proof, measure_value_share=_val_share(j_set_aside),
                measure_value_set_aside=j_set_aside, floor_full=floor_full)
            V.print_side_by_side("param-grad", doc, label=f"alpha_{f}")
        else:
            doc = V.multiplier_verdict(rows, bar, proof=proof, floor=floor_full)
        is_sm_only = isinstance(doc["verdict"], str) and doc["verdict"].startswith(V.AGREES_SMOOTH_PREFIX)
        alone[f] = V.sanitize_json({**rows[-1], "predicted": grads[f], "full_gradient": grads[f],
                                    "smooth_gradient": gs_f, "pass": doc["verdict"] == V.PASS,
                                    "offered": V.is_offered(doc["verdict"]), "smooth_only": is_sm_only, **doc})
        print(f"woof hex param-grad: alpha_{f} alone: {doc['verdict']}: {doc['reason']}", flush=True)
    alone_verdict, offered, withheld = V.multipliers_overall(alone)
    failing = [f for f in alone if alone[f]["verdict"] == V.FAIL]
    # a multiplier whose derivative is right at 1 +/- 1e-6 and which the model does not follow at 0.1 and 0.3 is no term to act on:
    # it keeps its verdict and goes with the ones not offered, its shares beside it (gfs_v17_verdict.follows_a_change)
    unfollowed = [f for f in offered if not V.follows_a_change(alone[f])]
    # a multiplier not checked alone is not offered: its share of the gradient is not checked by the together
    # ladder, where errors of two multipliers cancel. THE BREAKAGE THIS PREVENTS: the four largest were checked
    # alone and every other one was offered; qc 3 per cent too large and qr 3 per cent too small cancelled in the
    # together ladder and the door printed --proof PASS over both.
    unchecked = [f for f in PARAMS if f not in alone]
    why_unchecked = {f: ("not checked alone: its gradient is zero, so no ratio checks it" if not grads[f] else
                         "not checked alone: param-grad checks the four largest, at least 2 % of the largest, alone "
                         "(--check-all checks every multiplier with a gradient alone, one forward run a size)")
                     for f in unchecked}
    # then the offered multipliers moved together (alpha = 1 +/- h) on the centred ladder, from the table's third
    # size (0.1: a multiplier of 0 or 2 is another model, not a step along this one)
    moved = [f for f in PARAMS if f in offered]
    slope = sum(grads[f] for f in moved)
    only_moved = moved if set(moved) != set(PARAMS) else None
    tg_col_cache: dict[str, Any] = {}
    tg_grads: dict[str, dict] = {}
    if moved and small:
        # THE BREAKAGE THIS PREVENTS (240 km, 2 steps, 19 Dec 2026): the ladder in binary32 read 0.956, 1.016, 1.051, 1.022, 0.952 and
        # 0.925 from 0.1 down and printed FAIL for four gradients that are right to 4e-5 each
        together = ({"verdict": V.NOT_JUDGEABLE, "rows": [], "reason": DAMPED_REASON, "mode": "damped"} if damped else
                    multipliers_right(r, moved, slope, jf, j0, xN, seed, bar))
        if together["verdict"] == V.NOT_JUDGEABLE and slope:   # then one size of a change, as the forecast would run it
            jp, jm = (jf(_forward_scaled(r, 1.0 + s * V.MULTIPLIER_SIZES_FROM, only=only_moved)) for s in (1, -1))
            rows = [{"h": V.MULTIPLIER_SIZES_FROM, "dJ_plus": jp - j0_cmp, "dJ_minus": jm - j0_cmp}]
            read = V.multiplier_holds({**together, "rows": rows}, slope, at_least=1)
            together = {**read, "rows": [*rows, *together["rows"]]}
    elif moved:
        tg_ctx = None
        if judge:
            def _tg_smooth_grads(s_sm):
                if "g" not in tg_grads:
                    tg_grads["g"] = _param_grads_for_seed(s_sm)
                return tg_grads["g"]
            tg_ctx = {"w": w, "metric": metric, "levels": levels, "column": r.column, "jf": jf,
                      "state_at": lambda h, branch_record=None: _forward_scaled(r, 1.0 + h, only=only_moved,
                                                                                branch_record=branch_record),
                      "smooth_deriv": lambda s_sm: sum(_tg_smooth_grads(s_sm)[f] for f in moved),
                      "out_col_cache": tg_col_cache}
        together = ladder(r, args, lambda h: jf(_forward_scaled(r, 1.0 + h, only=only_moved)),
                          j0_cmp, slope, seed, xN_cmp, bar, b["taylor_h"][2],
                          **({"branch_ctx": tg_ctx} if tg_ctx is not None else {}))
    else:
        together = {"verdict": V.NOT_JUDGEABLE, "rows": [], "reason": "no multiplier was checked alone and offered: "
                    "zero comparisons are not a check"}
    verdicts = {"together": together["verdict"], "alone": alone_verdict}
    judged = _param_grad_branch_union(judge, proof, failing, together, alone, offered, moved, grads, slope, bar,
                                      alone_col_data, tg_col_cache, region_cells, norm_w, col0, j0_cmp,
                                      _smooth_grads_cached, verdicts, floor_full)
    verdict = judged["verdict"] if judge else V.overall(verdicts)
    if together.get("mode") not in ("small sizes", "damped"):   # those were printed as they were read, or are few
        V.print_rows("param-grad", together)
    parts = [f"gradient against the forward run with the {'judged' if unfollowed else 'offered'} multipliers at 1 +/- h: "
             f"{together['verdict']}: {together['reason']}"]
    if alone:
        def _ratio(row):   # 0.7.1's form without the word; a ratio the judge could not form reads "none"
            v = row.get("ratio")
            if not judge:
                return f"{v:.4f}"
            return f"{v:.4f}" if v is not None and math.isfinite(float(v)) else "none"
        parts.append("alone: " + ", ".join(f"alpha_{f} {alone[f]['verdict']} (centred ratio "
                                           + ", ".join(_ratio(row) for row in alone[f]["rows"]) + ")"
                                           for f in alone))
    smooth_only = judged["smooth_only"] if judge else {}
    if judge and judged["common"] is not None:
        c = judged["common"]
        parts.append(f"common smooth re-check ({c['smooth_columns']}/{c['total_columns']} cols): {verdicts['common_smooth']}")
    if smooth_only:
        parts.append("smooth-columns only: " + ", ".join(f"alpha_{f}" for f in smooth_only))
    if unfollowed:
        parts.append("right, and not offered to act on, as the model does not follow it at the size of a change: "
                     + ", ".join(f"alpha_{f}" for f in unfollowed))
    if withheld:
        parts.append("not offered: " + ", ".join(f"alpha_{f}" for f in withheld))
    if unchecked:
        parts.append("not checked alone, not offered: " + ", ".join(f"alpha_{f}" for f in unchecked))
    line = V.line("param-grad", verdict, parts)
    print(line, flush=True)
    why_unfollowed = {f: ("not a term to act on: its derivative is right, and the model does not follow it at the size of a change ("
                          + ", ".join(f"1 + {x['h']:g} gets {100.0 * x['up']:.0f} % and 1 - {x['h']:g} {100.0 * x['down']:.0f} %"
                                      for x in alone[f]["reach"]) + " of what it predicts)") for f in unfollowed}
    for f in unfollowed:
        print(f"woof hex param-grad: gfs_v17: dJ/d(alpha_{f}) is NOT OFFERED: {why_unfollowed[f]}", flush=True)
    for f in withheld:
        print(f"woof hex param-grad: gfs_v17: dJ/d(alpha_{f}) is NOT OFFERED: {alone[f]['reason']}", flush=True)
    for f in unchecked:
        print(f"woof hex param-grad: gfs_v17: dJ/d(alpha_{f}) is NOT OFFERED: {why_unchecked[f]}", flush=True)
    offered = [f for f in offered if f not in unfollowed]
    not_offered = [f for f in PARAMS if f not in offered]
    check = {"verdict": verdict, "pass": verdict == V.PASS, "offered": verdict in V.OFFERED, "parts": verdicts,
             "taylor": together, "alone": alone, "failing": failing, "not_offered": withheld,
             "not_checked_alone": unchecked, "not_followed": unfollowed, "moved_together": moved, "line": line,
             "bars": _bars_doc(b)}
    why = {**why_unchecked, **{f: alone[f]["reason"] for f in alone}, **why_unfollowed}
    params = {"what": "one multiplier on each tendency the GFS v17 physics hands the dynamics; 1 is the "
                      "forecast; offered only when checked alone",
              "gradient": {f: grads[f] for f in PARAMS if f in offered},
              "not_offered": {f: {"value": grads[f], "why": why[f]} for f in not_offered}}
    if judge:
        bad = set(failing) | set(judged["failing_common"])
        check.update({"offered": V.is_offered(verdict), "smooth_only": verdict.startswith(V.AGREES_SMOOTH_PREFIX),
                      "failing": sorted(bad), "smooth_only_multipliers": list(smooth_only), "branch_judge": True,
                      **({"branch_union": judged["union"]} if judged["union"] is not None else {}),
                      **({"common_smooth_recheck": judged["common"]} if judged["common"] is not None else {})})
        params["gradient"] = {f: grads[f] for f in PARAMS if f in offered and f not in smooth_only and f not in bad}
        for f in judged["failing_common"]:
            params["not_offered"][f] = {"value": grads[f], "why": judged["common"]["alone"][f]["reason"]}
        if smooth_only:
            params["smooth_only_gradient"] = smooth_only
        doc = V.sanitize_json({"metric": {"name": metric, "region": where, "levels": _levels_meta(metric, levels),
                                          "J": j0}, "params": params, "check": check,
                               "exit": V.exit_code(verdict)})
        r.receipt(doc)
        return V.exit_code(verdict)
    r.receipt({"metric": {"name": metric, "region": where, "levels": _levels_meta(metric, levels), "J": j0},
               "params": params, "check": check, "exit": V.EXIT[verdict]})
    names = lambda fs: ", ".join(f"alpha_{f}" for f in fs)
    act = sorted(offered, key=lambda f: -abs(grads[f])) if verdict in V.OFFERED else []
    said = [("Checked and followed by the model at the size of a change, so offered: "
             + ", ".join(f"alpha_{f} ({grads[f]:.4g} {METRICS[metric][1]})" for f in act)) if act else
            ("Found wrong, so nothing is offered: " + names(failing)) if failing else "No multiplier is offered"]
    if unfollowed:
        said.append(f"Not to act on: {names(unfollowed)}, whose derivative is right and which the model does not follow at changes "
                    "of 0.1 and 0.3")
    if withheld:
        said.append(f"Not judged: {names(withheld)}")
    if unchecked:
        said.append(f"Not checked: {names(unchecked)}")
    print("woof hex param-grad: " + ". ".join(said) + ".", flush=True)
    return V.EXIT[verdict]


def _param_grad_branch_union(judge, proof, failing, together, alone, offered, moved, grads, slope, bar,
                             alone_col_data, tg_col_cache, region_cells, norm_w, col0, j0_cmp, smooth_grads_cached,
                             verdicts, floor_full: float = 0.0) -> dict:
    """param-grad --branch-judge: one verdict over the multipliers checked alone and moved together when they set
    aside columns. The set-aside cells of every offered multiplier and of the together ladder are united; when the
    sets differ and the union is at most 5 per cent of the region, every offered multiplier and the together ladder
    are judged again on the one common smooth set (from the per-column values already read and one more adjoint),
    so no multiplier is offered on columns it was not checked on. Returns {"verdict", "union", "common",
    "smooth_only", "failing_common"}; without the word, {"verdict": None, ...} and nothing is computed."""
    out = {"verdict": None, "union": None, "common": None, "smooth_only": {}, "failing_common": []}
    if not judge:
        return out
    union_br = [alone[f]["branch_record"] for f in moved if isinstance(alone.get(f, {}).get("branch_record"), dict)]
    if isinstance(together.get("branch_record"), dict):
        union_br.append(together["branch_record"])
    union_cells, m_tot, k_tot = [], 0, 0
    if union_br:
        comb_v, m_tot, k_tot, union_cells = V.combine_branch_records(union_br, require_common_set=False)
        out["union"] = {"total_columns": m_tot, "smooth_columns": max(0, m_tot - k_tot), "set_aside_count": k_tot,
                        "set_aside_fraction": (k_tot / m_tot) if m_tot else 0.0, "set_aside_cells": union_cells,
                        "verdict": comb_v}
    need_common = False
    if (not proof and union_br and not failing and together["verdict"] not in (V.FAIL, V.NOT_JUDGEABLE)
            and all(alone[f]["verdict"] not in (V.FAIL, V.NOT_JUDGEABLE) for f in offered)
            and m_tot > 0 and k_tot > 0 and (k_tot / m_tot) <= V.MAX_SET_ASIDE_FRACTION):
        u_set = set(union_cells)
        docs = [alone[f].get("branch_record") for f in offered] + [together.get("branch_record")]
        need_common = any(not isinstance(br, dict) or set(int(c) for c in br.get("set_aside_cells", [])) != u_set
                          for br in docs)
    common_grads = None
    if need_common:
        common_mask = ~np.isin(region_cells, union_cells)
        common_grads, common_fl = smooth_grads_cached(union_cells, common_mask)
        w_share = float(np.sum(norm_w[~common_mask]))
        j_sa = float(np.sum(norm_w[~common_mask] * col0[~common_mask]))
        val_share = (j_sa / float(j0_cmp)) if (math.isfinite(float(j0_cmp)) and abs(float(j0_cmp)) > 1.0e-300) else None
        j0_sc = float(np.sum(norm_w[common_mask] * col0[common_mask]))
        summary = {"total_columns": m_tot, "smooth_count": m_tot - k_tot, "changed_count": k_tot,
                   "changed_fraction": float(k_tot / m_tot), "changed_local_mask": ~common_mask,
                   "changed_cells": list(union_cells), "by_scheme": {}, "by_size": []}
        re_alone, re_verdicts = {}, {}
        for f in offered:
            if f not in alone_col_data:
                re_alone[f] = {"verdict": V.NOT_JUDGEABLE, "reason": "per-column values unavailable for the common "
                                                                      "smooth re-check"}
                re_verdicts[f"alone_{f}"] = V.NOT_JUDGEABLE
                continue
            cdata, gs = alone_col_data[f], common_grads[f]
            rows_c = []
            for h_v, cp_v, cm_v in cdata["col_pairs"]:
                jp_s = float(np.sum(norm_w[common_mask] * cp_v[common_mask]))
                jm_s = float(np.sum(norm_w[common_mask] * cm_v[common_mask]))
                cen = (jp_s - jm_s) / (2.0 * h_v)
                rows_c.append({"h": h_v, "dJ_plus": jp_s - j0_sc, "dJ_minus": jm_s - j0_sc, "centred": cen,
                               "ratio": cen / gs if gs else float("nan")})
            doc = V.branch_judged_multiplier(
                cdata["rows"], rows_c, {**summary, "by_size": [{"h": float(x["h"]), "changed_count": k_tot}
                                                                for x in cdata["rows"]]},
                measure_weight_share=w_share, deriv_full=grads[f], deriv_smooth=gs, floor_smooth=common_fl, bar=bar,
                proof=proof, measure_value_share=val_share, measure_value_set_aside=j_sa, floor_full=floor_full)
            re_alone[f] = {"verdict": doc["verdict"], "reason": doc["reason"], "smooth_gradient": gs,
                           "smooth_columns": doc["smooth_columns"]}
            re_verdicts[f"alone_{f}"] = doc["verdict"]
            if doc["verdict"] == V.FAIL:
                out["failing_common"].append(f)
        if not (tg_col_cache and "col_cache" in tg_col_cache):
            re_tg = {"verdict": V.NOT_JUDGEABLE, "reason": "per-column values unavailable for the joint common "
                                                           "smooth re-check"}
        else:
            sizes, cc = tg_col_cache["sizes"], tg_col_cache["col_cache"]
            deriv_c = sum(common_grads[f] for f in moved)
            sm_doc = _eval_smooth_ladder(sizes, j0_sc, lambda h: float(np.sum(norm_w[common_mask]
                                                                           * cc[float(h)][common_mask])),
                                         deriv_c, common_fl, bar, None, proof, m_tot - k_tot, m_tot,
                                         tg_col_cache["how"])
            doc = V.branch_judged_ladder(
                tg_col_cache["full_doc"], sm_doc, {**summary, "by_size": [{"h": float(h), "changed_count": k_tot}
                                                                          for h in sizes]},
                measure_weight_share=w_share, deriv_full=float(slope), deriv_smooth=float(deriv_c),
                floor_smooth=common_fl, bar=bar, proof=proof, measure_value_share=val_share,
                measure_value_set_aside=j_sa)
            re_tg = {"verdict": doc["verdict"], "reason": doc["reason"], "smooth_columns": doc["smooth_columns"]}
        re_verdicts["together"] = re_tg["verdict"]
        out["common"] = {"total_columns": m_tot, "smooth_columns": m_tot - k_tot, "set_aside_cells": list(union_cells),
                         "alone": re_alone, "together": re_tg}
        if V.FAIL in re_verdicts.values():
            verdict = V.FAIL
        elif V.NOT_JUDGEABLE in re_verdicts.values():
            verdict = V.NOT_JUDGEABLE
        else:
            verdict = V.agrees_on_smooth(m_tot - k_tot, m_tot, k_tot)
        verdicts["common_smooth"] = verdict
    else:
        brs = [alone[f]["branch_record"] for f in offered
               if alone[f].get("smooth_only") and isinstance(alone[f].get("branch_record"), dict)]
        if (isinstance(together.get("verdict"), str) and together["verdict"].startswith(V.AGREES_SMOOTH_PREFIX)
                and isinstance(together.get("branch_record"), dict)):
            brs.append(together["branch_record"])
        verdict = V.overall(verdicts, branch_records=brs or None)
    if out["union"] is not None and verdict in (V.FAIL, V.NOT_JUDGEABLE):
        out["union"]["verdict"] = verdict
    out["verdict"] = verdict
    use_common = common_grads is not None and isinstance(verdict, str) and verdict.startswith(V.AGREES_SMOOTH_PREFIX)
    for f in offered:
        if not alone[f].get("smooth_only") or f in out["failing_common"]:
            continue
        br_f = alone[f].get("branch_record", {}) or {}
        out["smooth_only"][f] = V.sanitize_json({
            "smooth_value": common_grads[f] if use_common else alone[f]["smooth_gradient"],
            "full_value_not_fully_judged": grads[f],
            "checked_by": "alone+common" if use_common else "alone",
            "smooth_columns": (m_tot - k_tot) if use_common else br_f.get("smooth_columns"),
            "total_columns": m_tot if use_common else br_f.get("total_columns"),
            "set_aside_cells_not_judged": list(union_cells) if use_common else br_f.get("set_aside_cells", []),
            "verdict": verdict if use_common else alone[f]["verdict"]})
    return out


def parameters_to_check_alone(grads: dict, most: int = 4, share: float = 0.02) -> list[str]:
    """The multipliers param-grad checks one at a time: those whose gradient is at least ``share`` of the largest
    one's, largest first, at most ``most`` (each costs one forward run of the window)."""
    top = max((abs(g) for g in grads.values()), default=0.0)
    if top == 0.0:
        return []
    names = sorted((f for f in grads if grads[f] and abs(grads[f]) >= share * top), key=lambda f: -abs(grads[f]))
    return names[:most]


def scale_tendencies(tend: dict, alpha: float, only=None) -> dict:
    """The physics tendencies times ``alpha``: every one, or the tendency of ``only`` alone (a name of PARAMS, or
    several names)."""
    keys = None if only is None else {"d" + name for name in ([only] if isinstance(only, str) else only)}
    return {key: (v * alpha if keys is None or key in keys else v) for key, v in tend.items()}


def _forward_scaled(r: Run, alpha: float, only=None, branch_record=None) -> dict:
    """The window's forward with every physics tendency times ``alpha`` (or the tendencies named by ``only``)."""
    if getattr(r, "check_precision", "f32") == "f64":
        sh = r.f64_shadow()
        kw = dict(tendency_transform=lambda tend: scale_tendencies(tend, alpha, only), cache_step0_phase1=True)
        if branch_record is not None and _accepts_branch_record(sh.forward_from):
            kw["branch_record"] = branch_record
        end = sh.forward_from(r.window.x0, r.steps, **kw)
        return {k: end[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
    op = r.physics
    orig = op.forward_step

    def scaled(k, atm, scal, dt):
        return scale_tendencies(orig(k, atm, scal, dt), alpha, only)

    op.forward_step = scaled
    try:
        if branch_record is not None and _accepts_branch_record(r.window.forward_from):
            end = r.window.forward_from(r.window.x0, r.steps, branch_record=branch_record)
        else:
            end = r.window.forward_from(r.window.x0, r.steps)
    finally:
        op.forward_step = orig
    return {k: end[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}

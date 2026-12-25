"""Certified Noah profiles must remain byte-identical to their capture.

RE-PINNED 2026-09-17 (the 2.7.6 verification change) ON ONE CARD.  The fixture was
captured on 2026-07-30 (d63e2e2fc) against the certified v1.1.2 commit as
one change's before/after harness and nothing ran it before a cut; on
test host 1's RTX 4090 (compute capability 8.9, driver 610.57.04) at fc639c51f
its reading is: field_inventory_sha256 MOVED for all four profiles
(77a004176d274621b918e5f083b67a4c1a819d9cba605797d4b419ef099ae9a9 to
217f1bd3fadfab1669ee802cdbe4bd4202bf329014b971e2ccfc16ccf4db568b: the
state the harness hashes gained fields since July), and sha256 MOVED for
all four (wsm6_dudhia f4fafb37 to 590e09e8, thompson_dudhia to e7a7d684,
morrison_rte to 5ce45b7d, nssl2_rte to 1a6e4d09).  The trajectories step
the dycore, and every stepped run's bits moved by construction at the EOS
spelling 6b11e4c99 (2026-09-03, readings in its message) and again at the
Omega column kernel fc639c51f (readings under tests/data/receipts/
omega-column-scan/), and the phase-2 step pin shows the same builders give
different bits on an RTX 5070 Ti and an RTX 4090 (25 of 27 entries,
tests/data/receipts/pin-gates/), so a whole-trajectory digest is a property
of the card as well.  The fixture therefore records the card it describes,
this test skips with the reason on any other card, and a digest that moves
on the recorded card means a change to one of these four compositions
shipped without a reading: the fixer records one and re-pins by running
tools/certified_surface_identity.py on that card.

RE-PINNED 2026-12-23 at 157d2126fc (3.0.20), again on the RTX 4090 (compute
capability 8.9, NVRTC 13.4.92, cupy 14.2.0), in strict numerics, the mode
tests/conftest.py sets.  The tool now sets it too: a receipt written in fast
numerics, a plain process's default since 2.9.2, can never pass here.  The
capture commit 746365125 still reads the September digests through this
compiler, so the code moved them.  A bisect of every hashed array over the
main line since then, in the test's mode, names these merges (inner commit
in brackets; D the two Dudhia profiles, R the two RTE+RRTMGP ones):

- dde6ea6878 (10-01): advection keeps WRF's lid and mapped boundary
  transport [dc226e8209]; Thompson, R
- dd4908a0fd (10-01): diffusion defects against compiled WRF [83fde6032f]; D
- 1efb5a415e (10-01): WRF's final land Q2 cap [f6eb30981b]; q2 only, all
- 2871133480 (10-08): 2.8.8 Group A, diffusion in WRF's operation order and
  the acoustic unit's compile options [last step abb4e8d5ac]; all
- 3bf65e9c72 (10-12): Dudhia shortwave on WRF 4.6.1's words [726afd4748]; D
- 03e328aae2 (10-12): WRF 4.8's solar equation of time [acc2a96791]; all
- 5c66532fad (10-16): WRF's history rows, nine fields added [37a46172df],
  and Noah without fused multiply-adds [e16d8a7dbd]; all
- 037eb2bed5 (10-17): COSZEN and the boundary flux rows [830a31ec15];
  fields only, R
- bceb117f80 (10-19): the paired all-sky and clear-sky solve [29e917cbeb],
  whose message says "same words"; rounding in the heating, R
- f9695edc63 (10-20): SWDDIR, SWDDNI and SWDDIF; fields only, all
- f5e393fb8c (10-30): state/msfv_inv, the stored map word; fields only, all
- bf8a6678a9 (12-12): COSZEN with Dudhia shortwave [39044f4140]; fields
  only, D
- 51a0a327bf (12-15): the shortwave two-stream keeps energy in a
  non-absorbing cloud [167f2143fb]; R

23 Dec 2026: a second row, for compute capability 12.0 (``families``), where this test skipped until then: an RTX 5070 Ti
and an RTX 5090 give the same four digests at the same commit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import requires_gpu

FIXTURE = Path(__file__).with_name("fixtures") / "certified_surface_identity_v112.json"


@requires_gpu
def test_four_certified_noah_profiles_match_the_v112_trajectory_bytes():
    import _card_pins
    from tools.certified_surface_identity import run_profiles

    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    expected = _card_pins.digest_row(document)
    if expected is None:
        pytest.skip(f"the certified Noah profile digests are per card family and have a row for {document['card']!r} and "
                    f"for compute capability {sorted(document['families'])}; this is {_card_pins.device_name()!r} (compute "
                    f"capability {_card_pins.device_compute_capability()}).  Pin them on this card with "
                    "tools/certified_surface_identity.py and record the reading in this file's docstring.")
    got = run_profiles()
    assert set(got) == set(expected), "a certified profile appeared or disappeared"
    for profile in sorted(expected):
        assert got[profile]["field_inventory_sha256"] == expected[profile]["field_inventory_sha256"], (
            f"the field inventory of the {profile} trajectory changed: a field was "
            "added, dropped or reshaped; record which and re-pin")
    assert got == expected, (
        "a certified Noah profile trajectory moved on the card that captured it, "
        "so a change to that composition is shipping without a reading; record "
        "one and re-pin with tools/certified_surface_identity.py on this card")

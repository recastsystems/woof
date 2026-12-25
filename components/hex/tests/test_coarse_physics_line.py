"""Row 643 of the 20 Dec 2026 list: on meshes of 10 km and coarser hex runs convection_permitting where MPAS-A's own
default is mesoscale_reference, and a run said nothing of it. The physics line every command prints says so."""
from __future__ import annotations

from woof.hex.physics_default import describe

NAMED = "MPAS-A's own default at 10 km and coarser is mesoscale_reference: --physics-suite mesoscale_reference runs it"


def test_a_coarse_run_on_the_default_names_mpas_own_suite():
    line = describe([], 15000.0)
    assert line.startswith("physics: convection_permitting, the default at this spacing (") and NAMED in line


def test_a_fine_run_or_a_named_suite_says_nothing_of_it():
    assert NAMED not in describe([], 3000.0)
    assert NAMED not in describe(["--physics-suite", "convection_permitting"], 15000.0)
    assert NAMED not in describe(["--physics-suite", "mesoscale_reference"], 15000.0)

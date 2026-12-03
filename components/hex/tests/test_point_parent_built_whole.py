"""A point region's parent is sized and built whole; the card prices only the cull.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 rehearsal HX7, 26 Nov 2026): `mesh-plan --point 34.0,-118.3 --fine-dx-m 3000
--background-km 96 --radius-km 324 --card 16gb --generate` said FITS, and the generator, handed the card, held the
136,668-cell parent to 127,051 cells and refused the build."""
import inspect

import pytest

from woof.hex import mesh_point


def test_the_plan_sizes_the_parent_without_the_card():
    source = inspect.getsource(mesh_point.plan_point)
    call = source[source.index("sizing = dry_run("):source.index("refuse_unbuildable_parent(sizing)")]
    assert "card=None" in call and "vram_gib=None" in call


def test_the_build_hands_the_generator_no_card():
    source = inspect.getsource(mesh_point)
    build = source[source.index('argv: list[Any] = [mesh_exe, "--spec"'):source.index('log(f"GENERATE')]
    assert '"--card"' not in build and '"--vram-gib"' not in build


def test_a_parent_the_generator_would_shrink_is_refused_at_the_plan():
    with pytest.raises(mesh_point.PointPlanRefusal, match="127,051 cells where these spacings need 136,668"):
        mesh_point.refuse_unbuildable_parent({"target_cells": 127051, "predicted_cells": 136668})
    mesh_point.refuse_unbuildable_parent({"target_cells": 136668, "predicted_cells": 136668})
    mesh_point.refuse_unbuildable_parent({"predicted_cells": 136668})

# SPDX-License-Identifier: Apache-2.0
"""A generator ask whose coarse seeding leaves a non-manifold vertex is asked again, not refused. No card, no network.

THE BREAKAGE (render-anywhere item 1, Svalbard, hex 0.6.2, 22 Nov 2026): a 120 km globe with two 3 km polygons,
north-west Spitsbergen and the Barents Sea, stopped at its first stage with "the ring around generator 1051 closes
early ... which is a non-manifold vertex". The same ask built when moved 0.3 degrees, and built with 121,100 cells
for the generator's own 121,026.
"""
import stat
import sys

import pytest

from woof.hex import mesh_ask, mesh_point

REFUSED = """SIZED\t51983\t51982.5\t3.000\t120.000
RAMP\tlinear\t1.5\t3\t1
MULTIGRID\t3\t1893\t121026
rw_mpas_mesh: the ring around generator 1051 closes early, after fewer than its 10 triangles; the triangles around it \
form more than one loop, which is a non-manifold vertex
"""


def test_the_reseed_asks_for_a_fraction_of_a_per_cent_more_cells_and_nothing_else():
    argv = ["rw_mpas_mesh", "--spec", "s.json", "--out", "g.nc", "--card", "rtx-5090", "--geometry", "2"]
    again = mesh_ask.reseeded_generator_argv(argv, REFUSED, 0)
    assert again == ["rw_mpas_mesh", "--spec", "s.json", "--out", "g.nc", "--geometry", "2", "--cells", "121087"]
    counts = [int(mesh_ask.reseeded_generator_argv(argv, REFUSED, k)[-1]) for k in range(len(mesh_ask.RESEED_STEPS))]
    assert counts == sorted(set(counts)) and all(121026 < c <= 121026 * 1.004 + 1 for c in counts)
    assert mesh_ask.reseeded_generator_argv(argv, REFUSED, len(mesh_ask.RESEED_STEPS)) is None
    # any other refusal is the generator's to say, unchanged
    assert mesh_ask.reseeded_generator_argv(argv, "rw_mpas_mesh: the transition is too steep", 0) is None
    assert "Moving one fine region's edge" in mesh_ask.reseed_refusal([121087])


FAKE = """#!{python}
import sys
argv = sys.argv[1:]
cells = argv[argv.index("--cells") + 1] if "--cells" in argv else None
with open({calls!r}, "a") as f:
    f.write(" ".join(argv) + "\\n")
if cells is None:
    sys.stdout.write({refused!r})
    sys.stderr.write("rw_mpas_mesh: the ring around generator 1051 closes early, which is a non-manifold vertex\\n")
    sys.exit(1)
sys.stdout.write("MULTIGRID\\t3\\t1894\\t" + cells + "\\nDERIVED\\t" + cells + "\\n")
"""


def test_a_door_built_mesh_is_reseeded_and_built(tmp_path, monkeypatch):
    from woof.hex import prep_store

    engine = tmp_path / "rw_mpas_mesh"
    calls = tmp_path / "calls.txt"
    engine.write_text(FAKE.format(python=sys.executable, calls=str(calls), refused=REFUSED))
    engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(prep_store, "run_or_fetch", lambda argv, runner: {"completed": runner(argv)})
    done = mesh_point._run([str(engine), "--spec", "s.json", "--out", str(tmp_path / "g.nc")], what="rw_mpas_mesh",
                           log=tmp_path / "mesh.log")
    assert done.returncode == 0 and "121087" in done.stdout
    assert [line.split()[-1] for line in calls.read_text().splitlines()] == [str(tmp_path / "g.nc"), "121087"]


def test_a_refusal_that_is_not_the_seeding_fault_is_unchanged(tmp_path, monkeypatch):
    from woof.hex import prep_store

    engine = tmp_path / "rw_mpas_mesh"
    engine.write_text(f"#!{sys.executable}\nimport sys\nsys.stderr.write('rw_mpas_mesh: the transition is too "
                      "steep\\n')\nsys.exit(1)\n")
    engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(prep_store, "run_or_fetch", lambda argv, runner: {"completed": runner(argv)})
    with pytest.raises(mesh_point.PointPlanRefusal, match="too steep") as refused:
        mesh_point._run([str(engine), "--spec", "s.json"], what="rw_mpas_mesh")
    assert "could not seed" not in str(refused.value)

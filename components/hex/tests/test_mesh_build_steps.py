"""Row 9113 of the 20 Dec 2026 list: building a regional mesh printed "HALO STATIC HOLDS: values carried at most 0
rings" and "coordination 5: 450, 6: 70106", which tell a forecaster nothing about what is happening or how long it has
taken. The console has one plain line a step with its time; every check is in the build log."""
from __future__ import annotations

import io

from woof.hex import mesh_point
from test_mesh_point import _generate_with


def test_the_checks_go_to_the_log_and_the_steps_to_the_console(tmp_path):
    console = io.StringIO()
    steps = mesh_point.BuildSteps(tmp_path / "logs" / "mesh-build.log", console)
    steps("HALO STATIC HOLDS: values carried at most 0 rings (+2 stencil), the cut 9 rings inside the halo's rim")
    steps("ADMIT t-cull.grid.nc: dual edges 0.07, coordination {'5': 450, '6': 70106}, min dcEdge 2443.520 m, dt 18 s "
          "(limit 22.7 s, 1.26x)")
    steps("STATIC t-halo.static.nc written in 41.2 s")
    print("RECEIPT /x/t-cull.grid.receipt.json", file=steps)
    steps.close()
    said = console.getvalue().splitlines()
    assert said[0].startswith("mesh: the cells pass their checks (the mesh admits a step of 18 s; "
                              "the forecast says the step it runs); ")
    assert said[1].startswith("mesh: terrain, land use and soil are laid on the cells (41.2 s); ")
    assert len(said) == 2 and not any("HALO" in line or "coordination" in line for line in said)
    kept = (tmp_path / "logs" / "mesh-build.log").read_text(encoding="utf-8")
    assert "HALO STATIC HOLDS" in kept and "coordination" in kept and "RECEIPT /x/t-cull" in kept


def test_a_build_on_the_console_prints_plain_steps(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mesh_point, "thirty_second_supersample", lambda grid: 1)   # the stand-in grids are bytes
    _generate_with(tmp_path, monkeypatch, static_checks=[True], vertical_checks=[True], log=print)
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines[0].startswith("mesh: building; every check is in ")
    assert all(line.startswith("mesh: ") for line in lines), lines
    assert any("the cells are built" in line for line in lines) and lines[-1].startswith("mesh: the mesh is ready")
    assert any("the region is cut: 10 cells" in line for line in lines)
    kept = (tmp_path / "out" / "logs" / "mesh-build.log").read_text(encoding="utf-8")
    assert "GENERATE" in kept and "ROW " in kept and "RECEIPT" in kept


def test_a_zoom_globe_s_checks_go_to_its_build_log(tmp_path):
    console = io.StringIO()
    with mesh_point.BuildSteps(tmp_path / "mesh-build.log", console, clock=False) as checks:
        checks("ADMIT mesh.grid.nc: dual edges 0.0746, coordination {'5': 204, '6': 102518, '7': 192}, min dcEdge "
               "2443.520 m, dt 18 s (limit 22.7 s, 1.26x)")
    assert console.getvalue() == ("mesh: the cells pass their checks (the mesh admits a step of 18 s; "
                                  "the forecast says the step it runs)\n")
    assert "coordination" in (tmp_path / "mesh-build.log").read_text(encoding="utf-8")

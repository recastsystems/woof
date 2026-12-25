# SPDX-License-Identifier: Apache-2.0
"""``--source-table``: a point source on the suites a user runs (host-only: the table, the mass, the doors).

THE BREAKAGE THESE PREVENT (woof hex 0.7.13): `woof hex pair` and `--source-table` were in the README and the help, and
every physics choice in the package refused them.
"""

from __future__ import annotations

import argparse
import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import pair_door, point_release as PR

START = "2025-05-16_18:00:00"
TABLE = """# settling_m_s = 0.01
time, lat, lon, height_m, rate_kg_s
2025-05-16T18:10:00Z, 38.10, -85.60, 50, 2.0
2025-05-16T19:10:00Z, 38.10, -85.60, 50, 0
"""


def _table(tmp_path, text=TABLE):
    path = tmp_path / "source.csv"
    path.write_text(text, encoding="utf-8")
    return path


def _mesh(n=21, step=0.03):
    lat, lon = np.meshgrid(38.1 + step * (np.arange(n) - n // 2), -85.6 + step * (np.arange(n) - n // 2), indexing="ij")
    mesh = SimpleNamespace(n_cells=n * n, arrays={"latCell": np.radians(lat.ravel()), "lonCell": np.radians(lon.ravel())})
    return mesh, np.full(n * n, 9.0e6)


def _release(tmp_path, text=TABLE):
    mesh, area = _mesh()
    return PR.PointRelease(PR.read_table(_table(tmp_path, text)), mesh=mesh, area=area, start_text=START), area


def _air(area, levels=10):
    z = np.arange(levels + 1, dtype=np.float64)[:, None] * 100.0 + 250.0       # 250 m of terrain under every column
    z = np.repeat(z, area.size, axis=1)
    rho = np.full((levels, area.size), 1.1, dtype=np.float32)
    q = np.zeros((3, levels, area.size), dtype=np.float32)
    transport = SimpleNamespace(species=[SimpleNamespace(name="plume")], offset=2, emitted=np.zeros((1, area.size)))
    return z, rho, q, transport


def test_the_suite_route_hands_the_operator_its_storage_width(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (0.7.15, a 3 km region of 59,403 cells): MPAS's storage holds one cell beyond the mesh's,
    the step-end density and heights came at that width and the diffusivity at the mesh's, and the first step stopped:
    "chemistry density, diffusivity and vertical geometry shapes differ"."""
    from woof.hex.mpasphys import chemistry_v842 as C
    import woof.hex.chem_transport as T
    mesh, area = _mesh()
    mesh.arrays["areaCell"] = area
    n, levels = mesh.n_cells, 4
    chem = C.SuiteChemistry(None, source_table=_table(tmp_path), registry_names=("qv", "qc"), mesh=mesh, nlev=levels,
                            grid_path=tmp_path / "grid.nc", start_text=START)
    atmosphere = SimpleNamespace(state=SimpleNamespace(scalars=np.zeros((3, levels, n + 1), np.float32)))
    built = {}

    class Operator:
        def __init__(self, config, *, cache, area, nlev, ncells, solved=None):
            built.update(area=area, nlev=nlev, ncells=ncells, solved=solved)

    monkeypatch.setattr(T, "ChemistryTransport", Operator)
    monkeypatch.setattr(C.SuiteChemistry, "_refresh_driver", lambda self: None)
    monkeypatch.setattr(C.SuiteChemistry, "_attach_inputs", lambda self: None)
    chem.bind(dycore=SimpleNamespace(atmosphere=atmosphere), cache=None, coupling=None)
    assert (built["nlev"], built["ncells"], built["solved"]) == (levels, n + 1, n)
    assert built["area"].shape == (n + 1,) and built["area"][n] == 0 and built["area"][:n].sum() == pytest.approx(area.sum())
    columns = SimpleNamespace(rho_dry=np.ones((levels, n + 1), np.float32), z_p=np.ones((levels + 1, n + 1), np.float32))
    monkeypatch.setattr(chem, "_columns", lambda atmosphere: columns)
    kzh = np.arange(levels * n, dtype=np.float32).reshape(levels, n) + 1.0
    session = SimpleNamespace(field=lambda pool, name: kzh)
    rho, z, kh = chem.step_columns(session, atmosphere)
    assert rho.shape == kh.shape == (levels, n + 1) and z.shape == (levels + 1, n + 1)
    assert not kh[:, n].any() and (kh[:-1, :n] == kzh[1:]).all() and not kh[-1].any()


def test_the_mass_of_the_table_is_the_mass_in_the_air(tmp_path):
    release, area = _release(tmp_path)
    z, rho, q, transport = _air(area)
    atmosphere = SimpleNamespace(state=SimpleNamespace(scalars=q))
    for step in range(1, 301):
        release.apply(transport, atmosphere, rho=rho, z=z, end=18.0 * step, dt=18.0)
    want = 2.0 * 3600.0
    held = float((q[2] * rho * 100.0 * area).sum())
    assert held == pytest.approx(want, rel=1e-5) and release.released_kg == pytest.approx(want)
    assert float((transport.emitted * area).sum()) == pytest.approx(want)
    level, cell = np.argwhere(q[2] > 0)[0]
    assert np.count_nonzero(q[2]) == 1 and (level, cell) == (0, (21 * 21) // 2)     # 50 m above the ground, not the sea
    assert not q[:2].any()


def test_a_moving_source_leaves_its_mass_along_its_track(tmp_path):
    release, area = _release(tmp_path, "time lat lon height_m rate_kg_s\n0 38.1 -85.8 850 1\n360 38.1 -85.4 850 0\n")
    z, rho, q, transport = _air(area)
    atmosphere = SimpleNamespace(state=SimpleNamespace(scalars=q))
    for step in range(1, 21):
        release.apply(transport, atmosphere, rho=rho, z=z, end=18.0 * step, dt=18.0)
    assert release.released_kg == pytest.approx(360.0)
    cells = np.flatnonzero(q[2, 8])
    assert len(cells) >= 13 and set(cells // 21) == {10}     # every cell of the row under the track, none beside it


def test_a_line_that_cannot_be_read_is_named(tmp_path):
    for text, words in (("lat lon\n", "the first line names the columns"),
                        (TABLE.replace("50, 2.0", "fifty, 2.0"), "line 3: height_m is a number, not 'fifty'"),
                        (TABLE.replace("2025-05-16T18:10:00Z", "noon"), "line 3: time is a UTC time"),
                        (TABLE.replace("2.0", "0"), "releases nothing"),
                        (TABLE.replace("38.10, -85.60, 50, 2.0", "98.10, -85.60, 50, 2.0"), "lat 98.1 is not between"),
                        ("\n".join(TABLE.splitlines()[:3]), "two lines or more")):
        with pytest.raises(PR.PointReleaseError, match=words):
            PR.read_table(_table(tmp_path, text))
    with pytest.raises(PR.PointReleaseError, match="is not later than line 3"):
        PR.seconds_since(PR.read_table(_table(tmp_path, TABLE.replace("T19:10", "T17:10"))), START)


def test_a_source_off_the_mesh_or_before_the_start_is_refused(tmp_path):
    with pytest.raises(PR.PointReleaseError, match="km outside this forecast's mesh"):
        _release(tmp_path, TABLE.replace("38.10, -85.60, 50, 2.0", "45.0, -85.60, 50, 2.0"))
    with pytest.raises(PR.PointReleaseError, match="ends before the forecast starts"):
        PR.seconds_since(PR.read_table(_table(tmp_path)), "2025-05-17_00:00:00")


def _flags(tmp_path, *more):
    return ["--source-table", str(_table(tmp_path)), *more]


@pytest.mark.parametrize("suite", [None, "convection_permitting", "mesoscale_reference", "hrrrv5"])
def test_the_storm_suites_take_a_source_table(tmp_path, suite):
    from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal
    flags = _flags(tmp_path, *(("--physics-suite", suite) if suite else ()))
    assert forecast_args_slot_refusal(flags, limited_area=True, nominal_dx_m=3000.0, coarsest_dx_m=3000.0) is None


def test_a_suite_without_the_tracer_names_the_ones_that_have_it(tmp_path):
    from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal
    said = forecast_args_slot_refusal(_flags(tmp_path, "--physics-suite", "gfs_v17"), nominal_dx_m=60000.0)
    assert "gfs_v17 carries no point source" in said and "--physics-suite convection_permitting" in said


def test_a_plain_globe_with_a_source_takes_the_suite_that_carries_it(tmp_path, capsys):
    from woof.hex import global_door
    args = argparse.Namespace(forecast_arg=_flags(tmp_path), physics_row=None, source="gfs")
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 60000.0}) is None
    assert "carries the released tracer" in capsys.readouterr().err


def test_both_legs_of_a_pair_run_the_suite_that_carries_the_tracer(tmp_path):
    parser = argparse.ArgumentParser()
    pair_door.add_pair_arguments(parser)
    grid = tmp_path / "grid.nc"
    grid.write_bytes(b"x")
    arguments = parser.parse_args(["--grid", str(grid), "--init", str(grid), "--hours", "1", *_flags(tmp_path),
                                   "--pair-out", str(tmp_path / "pair")])
    request = pair_door.resolve_pair_request(arguments)
    for argv in (request.control_argv, request.treatment_argv):
        assert argv[argv.index("--physics-suite") + 1] == PR.DEFAULT_SUITE
    assert "--source-table" not in request.control_argv


def test_the_receipt_says_what_was_released(tmp_path):
    release, _area = _release(tmp_path)
    said = release.receipt()
    assert said["release_seconds"] == [600.0, 4200.0] and said["settings"]["settling_m_s"] == 0.01
    assert math.isclose(sum(p[3] for p in release.pieces(0.0, 1e6)), 7200.0)

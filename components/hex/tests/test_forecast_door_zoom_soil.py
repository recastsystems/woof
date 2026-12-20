"""A door's own mesh row binds with the suite's soil width, in memory, before the bind compares it.

THE BREAKAGE (a live run, 12 Dec 2026, a 3 km zoom globe from GFS with rrfs_v2_dev): the zoom
globe's row was written from the plain init (Noah's four soil levels); the forecast door replayed the soil for RUC
(nine) from the source analysis (prepare_forecast_init), and the bind, which since 0.7.1 widens the driver to the
suite's nine before it compares, refused "n_soil_levels=4, column physics requires 9" after the whole globe had been
prepared. The same suite on the same shape ran before 0.7.1.

Version 2 (fold check of version 1, 12 Dec 2026): the width is the suite's (so a preflight with the plain init and a
member roster bind as the run does), the loaded table is judged and patched in memory and no rows file is written
(they can be shared), a start on another vertical grid is refused by name, and the bind receipt records the change.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from woof.hex import forecast_door, mesh_rows  # noqa: E402

netCDF4 = pytest.importorskip("netCDF4")
ROW = "hex-vr-0123456789abcdef-12"


def _nc(path: Path, **dims) -> Path:
    with netCDF4.Dataset(str(path), "w", format="NETCDF3_CLASSIC") as ds:
        for name, size in dims.items():
            ds.createDimension(name, size)
        if "nCells" in dims:
            ds.createVariable("latCell", "f8", ("nCells",))[:] = np.linspace(0.6, 0.7, dims["nCells"])
            ds.createVariable("lonCell", "f8", ("nCells",))[:] = np.linspace(4.6, 4.7, dims["nCells"])
    return path


@pytest.fixture
def zoom(tmp_path, monkeypatch):
    """A zoom globe's row as mesh-plan --global-mesh writes it (55 levels, four soil levels), named in
    $WOOF_HEX_MESH_ROWS, the plain start (four soil levels) and the suite's (nine)."""
    grid = _nc(tmp_path / "g.grid.nc", nCells=12, nEdges=30, nVertices=24)
    static = _nc(tmp_path / "g.static.nc", nCells=12, nEdges=30, nVertices=24)
    spec = tmp_path / "g.spec.json"
    spec.write_text('{"background_km": 96}', encoding="utf-8")
    for name in ("g.grid.receipt.json", "g.static.receipt.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    row = mesh_rows.describe_generated(
        name=ROW, grid=grid, static=static, spec_path=spec, generator_receipt=tmp_path / "g.grid.receipt.json",
        static_receipt=tmp_path / "g.static.receipt.json", point_deg=(-35.58, -65.92), fine_dx_m=3000.0,
        core_radius_km=650.0, background_km=96.0, dt_seconds=18.0, n_levels=55,
        admission={"dual_edge_admission": {"ok": True}})
    assert row.n_soil_levels == 4
    rows = mesh_rows.write_rows(tmp_path / "mesh-rows.json", [row])
    monkeypatch.setenv(mesh_rows.MESH_ROWS_ENVIRONMENT, str(rows))
    plain = _nc(tmp_path / "init.nc", nCells=12, nVertLevels=55, nSoilLevels=4)
    ruc = _nc(tmp_path / "out.physics-init.nc", nCells=12, nVertLevels=55, nSoilLevels=9)
    return SimpleNamespace(rows=rows, plain=plain, ruc=ruc, grid=grid, static=static, tmp=tmp_path)


@dataclass(frozen=True)
class Binding:
    name: str
    n_levels: int
    n_interfaces: int
    n_soil_levels: int


def _request(zoom, init, mesh=ROW):
    return SimpleNamespace(mesh=mesh, init=init, grid=zoom.grid, static=zoom.static, time_integration_order=2,
                           acoustic_substeps=2, radiation_seconds=1800, dt_seconds=18.0, max_wind_m_s=100.0,
                           dynamics_overrides=(), physics_backend="rrfs_v2_dev", convection=None, pbl_cadence=None)


def _bind(zoom, monkeypatch, init, row_soil=4):
    seen = {}

    class Driver:
        proof = SimpleNamespace(N_SOIL_LEVELS=4)

        def _suite_adapter(self, backend):
            return SimpleNamespace(soil_levels_for=lambda name: 9)

        def _rebind_soil_levels(self, n):
            self.proof.N_SOIL_LEVELS = n

    class Module:
        MeshBindingError = RuntimeError
        MESH_BINDINGS = {ROW: Binding(ROW, 55, 56, row_soil)}

        @classmethod
        def bind_mesh(cls, proof, mesh, **kwargs):
            if cls.MESH_BINDINGS[mesh].n_soil_levels != proof.N_SOIL_LEVELS:
                raise RuntimeError(f"n_soil_levels={cls.MESH_BINDINGS[mesh].n_soil_levels}, column physics requires "
                                   f"{proof.N_SOIL_LEVELS}")
            seen["row"] = cls.MESH_BINDINGS[mesh].n_soil_levels
            return {"rebound": True}

    import woof.hex.physics_backend_admission as admission
    monkeypatch.setattr(admission, "resolve_backend", lambda name: name)
    return forecast_door._bind(Module, Driver(), _request(zoom, init)), seen, Module


def test_the_run_binds_its_converted_start_with_the_suites_nine_and_writes_no_rows_file(zoom, monkeypatch):
    before = zoom.rows.read_bytes()
    receipt, seen, module = _bind(zoom, monkeypatch, zoom.ruc)
    assert seen == {"row": 9} and module.MESH_BINDINGS[ROW].n_soil_levels == 9
    assert receipt["mesh_row_soil_levels"] == {"mesh": ROW, "row_soil_levels": 4, "soil_levels": 9}
    assert zoom.rows.read_bytes() == before


def test_a_preflight_with_the_plain_start_binds_as_the_run_does(zoom, monkeypatch):
    # The plain start carries its source-analysis provenance, so the run converts it: the preflight binds.
    Path(str(zoom.plain) + ".provenance.json").write_text("{}", encoding="utf-8")
    receipt, seen, _ = _bind(zoom, monkeypatch, zoom.plain)
    assert seen == {"row": 9} and receipt["rebound"] is True


def test_a_preflight_refuses_a_start_the_run_cannot_convert(zoom, monkeypatch):
    with pytest.raises(forecast_door.ForecastDoorRefusal, match="4 soil levels and no source-analysis provenance"):
        _bind(zoom, monkeypatch, zoom.plain)


def test_a_start_on_another_grid_is_refused_even_when_the_soil_agrees(zoom, monkeypatch):
    other = _nc(zoom.tmp / "other.nc", nCells=12, nVertLevels=59, nSoilLevels=9)
    with pytest.raises(forecast_door.ForecastDoorRefusal, match="has 59 levels and mesh .* was built for 55"):
        _bind(zoom, monkeypatch, other, row_soil=9)


def test_nothing_is_read_when_the_loaded_table_agrees(zoom, monkeypatch):
    def no_read(*a, **k):
        raise AssertionError("the rows files were read although nothing differs")
    monkeypatch.setattr(mesh_rows, "load_rows", no_read)
    receipt, seen, _ = _bind(zoom, monkeypatch, zoom.ruc, row_soil=9)
    assert seen == {"row": 9} and "mesh_row_soil_levels" not in receipt


def test_agreement_is_judged_on_the_loaded_table_not_the_file(zoom, monkeypatch):
    # Another run rewrote the shared file to nine: this process's table still says four, and is patched.
    from dataclasses import replace
    nine = [replace(r, n_soil_levels=9) for r in mesh_rows.read_rows(zoom.rows)]
    mesh_rows.write_rows(zoom.rows, nine)
    receipt, seen, _ = _bind(zoom, monkeypatch, zoom.ruc, row_soil=4)
    assert seen == {"row": 9} and receipt["mesh_row_soil_levels"]["row_soil_levels"] == 4


def test_a_start_on_another_vertical_grid_is_refused_by_name(zoom, monkeypatch):
    other = _nc(zoom.tmp / "other.nc", nCells=12, nVertLevels=59, nSoilLevels=9)
    with pytest.raises(forecast_door.ForecastDoorRefusal, match="has 59 levels and mesh .* was built for 55"):
        _bind(zoom, monkeypatch, other)


def test_a_shipped_row_and_an_agreeing_row_are_left_alone(zoom):
    module = SimpleNamespace(MESH_BINDINGS={"x1.40962": Binding("x1.40962", 55, 56, 4)})
    assert forecast_door._rows_follow_init(module, _request(zoom, zoom.ruc, mesh="x1.40962"), 9) is None
    assert module.MESH_BINDINGS["x1.40962"].n_soil_levels == 4
    module = SimpleNamespace(MESH_BINDINGS={ROW: Binding(ROW, 55, 56, 4)})
    assert forecast_door._rows_follow_init(module, _request(zoom, zoom.plain), 4) is None
    assert forecast_door._rows_follow_init(module, SimpleNamespace(mesh=None), 9) is None


def test_unreadable_rows_are_a_named_refusal(zoom):
    zoom.rows.write_text("{not json", encoding="utf-8")
    module = SimpleNamespace(MESH_BINDINGS={ROW: Binding(ROW, 55, 56, 4)})
    with pytest.raises(forecast_door.ForecastDoorRefusal, match="could not read the run's mesh rows"):
        forecast_door._rows_follow_init(module, _request(zoom, zoom.ruc), 9)


def test_a_roster_member_whose_start_is_not_the_suites_soil_is_prepared(zoom, monkeypatch):
    from woof.hex import init_physics, multi_member
    calls = []
    monkeypatch.setattr(init_physics, "prepare_forecast_init", lambda init, dest, physics, start, mesh=None: (
        (calls.append(Path(init).name) or zoom.ruc, {}) if Path(init).name == "init.nc" else (init, None)))
    physics = {"selectors": {"config_lsm_scheme": "sf_ruc"}}
    member = SimpleNamespace(init=zoom.plain, out=zoom.tmp / "m0" / "out.nc", physics_resolution=physics,
                             start_time="2026-12-12_12:00:00", mesh=ROW)
    from dataclasses import make_dataclass
    Request = make_dataclass("Request", ["init", "out", "physics_resolution", "start_time", "mesh"])
    got = multi_member.member_start("m0", Request(**vars(member)))
    assert calls == ["init.nc"] and got.init == zoom.ruc
    same = Request(**{**vars(member), "init": zoom.ruc})
    assert multi_member.member_start("m1", same) is same

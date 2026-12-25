"""Every map of a registered quasi-uniform globe is headlined with the spacing the mesh is registered and ordered at."""

import json
from pathlib import Path

from woof.hex import products_door
from test_products_door import _arguments, _histories, _points_stand_in, _stand_in_engines


def test_a_registered_uniform_globe_names_its_own_spacing(monkeypatch, tmp_path):
    uniform = {"x1.40962.grid.nc"}
    monkeypatch.setattr(products_door, "mesh_is_uniform_globe", lambda mesh: Path(mesh).name in uniform)
    assert products_door.registered_uniform_spacing(None, tmp_path / "x1.40962.grid.nc") == "120 km"
    # a variable mesh (its registry row names only its finest spacing), and a mesh no registered row names, keep the
    # converter's measured spacing
    assert products_door.registered_uniform_spacing(None, tmp_path / "x4.163842.grid.nc") is None
    assert products_door.registered_uniform_spacing(None, tmp_path / "my-mesh.grid.nc") is None
    assert products_door.registered_uniform_spacing(None, tmp_path / "my-mesh.grid.nc") is None


def test_every_view_of_the_120_km_globe_is_headlined_120_km(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=True, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "registered_uniform_spacing", lambda name, mesh: "120 km")
    args = _arguments(tmp_path, _histories(tmp_path))
    assert products_door.run_products(args) == 0
    labels = {c[c.index("--window") + 1]: c[c.index("--grid-label") + 1]
              for stage, c in seen if stage == "CONVERT" and "--grid-label" in c}
    assert labels and all(label.endswith(" 120 km") for label in labels.values()), labels
    assert labels[products_door.DEFAULT_REGIONS["europe"]] == "Europe 120 km"

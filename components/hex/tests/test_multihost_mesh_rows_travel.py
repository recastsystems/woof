"""A joined host's ranks bind the lead's runtime mesh row (woof hex 0.7.6 refused: "neither None nor ...static.nc
declares nVertLevels", the row file being on the lead's disk only)."""
import json
import os

from woof.hex import mesh_rows
from woof.hex.drivers import samehost_rank_group_v841 as group


def test_rows_on_the_lead_travel_and_are_adopted_where_missing(tmp_path, monkeypatch):
    lead_rows = tmp_path / "lead" / "own-mesh-rows.json"
    lead_rows.parent.mkdir()
    document = {"rows": [{"name": "hex-x1.2621442-native", "n_levels": 127}], "schema": "gpuwm-hex.mesh-rows/v1"}
    lead_rows.write_text(json.dumps(document))
    monkeypatch.setenv(mesh_rows.MESH_ROWS_ENVIRONMENT, str(lead_rows))
    texts = group.mesh_rows_snapshot()
    assert [json.loads(text) for text in texts] == [document]
    lead_rows.unlink()   # the joined host: the env names a path this host does not have
    adopted = group.adopt_mesh_rows(texts)
    assert len(adopted) == 1 and json.loads(open(adopted[0]).read()) == document
    assert os.environ[mesh_rows.MESH_ROWS_ENVIRONMENT] == adopted[0]


def test_rows_present_here_are_left_alone(tmp_path, monkeypatch):
    rows = tmp_path / "rows.json"
    rows.write_text("{}")
    monkeypatch.setenv(mesh_rows.MESH_ROWS_ENVIRONMENT, str(rows))
    assert group.adopt_mesh_rows(["{}"]) == []
    assert os.environ[mesh_rows.MESH_ROWS_ENVIRONMENT] == str(rows)

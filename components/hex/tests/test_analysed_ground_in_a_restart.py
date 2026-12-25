"""A forecast restarted with an analysis takes the analysis's skin and soil, and its receipt says what was read.

As shipped in 0.7.15 the restart read the air alone: the skin and top soil a WOOF-RDA analysis corrects were dropped
without a word."""
from types import SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex.cycle.analysed_ground import (GROUND_FIELDS, NOAH_LAYERS_M, _four_layers, _layer_means,  # noqa: E402
                                           lay_backend_ground, lay_native_ground)
from woof.hex.jedi_contract import RUC_NINE_LEVEL_DEPTHS_M, interim_soil_levels  # noqa: E402

VALID = "2024-05-21_13:00:00"
CELLS, LAYERS = 12, 9


def analysis(path, *, layers=LAYERS, leave_out=(), skin=None, soil=None, vapour=None):
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as opened:
        opened.createDimension("Time", None)
        opened.createDimension("StrLen", 64)
        opened.createDimension("nCells", CELLS)
        opened.createDimension("nSoilLevels", layers)
        time = opened.createVariable("xtime", "S1", ("Time", "StrLen"))
        for record, text in enumerate(("2024-05-21_12:00:00", VALID)):
            time[record] = np.array(list(text.ljust(64)), "S1")
        for name in GROUND_FIELDS:
            if name in leave_out:
                continue
            soil_field = name in ("tslb", "smois", "sh2o")
            variable = opened.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels") if soil_field else ("Time", "nCells"))
            words = own(name, layers)
            variable[0] = 0.0
            if name == "skintemp" and skin is not None:
                words = words + skin
            if name == "tslb" and soil is not None:
                words = words + soil
            variable[1] = words.T
        if vapour is not None:
            opened.createDimension("nVertLevels", 2)
            variable = opened.createVariable("qv", "f4", ("Time", "nCells", "nVertLevels"))
            variable[0], variable[1] = 0.0, np.stack([vapour, np.full(CELLS, 9.0)], axis=1)
    return path


def own(name, layers=LAYERS):
    base = {"skintemp": 288.0, "tslb": 286.0, "smois": 0.25, "sh2o": 0.25}.get(name, 0.0)
    if name in ("tslb", "smois", "sh2o"):
        return np.full((layers, CELLS), base, np.float32)
    return np.full(CELLS, base, np.float32)


def warmer(cells=(3, 4, 7)):
    skin = np.zeros(CELLS, np.float32)
    skin[list(cells)] = 2.0
    soil = np.zeros((LAYERS, CELLS), np.float32)
    soil[0, list(cells)], soil[1, list(cells)], soil[2, list(cells)] = 1.5, 1.0, 0.5
    return dict(skin=skin, soil=soil)


class Pools:
    """The land pools of the MPAS route, a garbage column wider than the region."""

    def __init__(self):
        self.words = {name: np.asfortranarray(np.pad(own(name), [(0, 0)] * (own(name).ndim - 1) + [(0, 1)],
                                                     constant_values=-999.0)) for name in GROUND_FIELDS}
        self.written = []

    def get_field(self, pool, name, *, level=1):
        return self.words[name].copy(order="F")

    def put_field(self, pool, name, value, *, level=1, nlevels=1):
        assert value.shape == self.words[name].shape and value.dtype == np.float32
        self.words[name] = value
        self.written.append(name)


LAYOUT = SimpleNamespace(configs={"config_start_time": VALID}, dimensions={"nCells": CELLS},
                         fields=[dict(name=name, pool="sfc_input", pool_name=name, nlevels=1) for name in GROUND_FIELDS])


def test_the_restart_goes_on_from_the_analysed_skin_and_top_soil(tmp_path):
    native, change = Pools(), warmer()
    receipt = lay_native_ground(native, LAYOUT, analysis(tmp_path / "an.nc", **change))
    assert sorted(native.written) == ["skintemp", "tslb"]
    np.testing.assert_array_equal(native.words["skintemp"][:CELLS], own("skintemp") + change["skin"])
    np.testing.assert_array_equal(native.words["tslb"][:, :CELLS], own("tslb") + change["soil"])
    assert native.words["skintemp"][CELLS] == -999.0 and (native.words["tslb"][:, CELLS] == -999.0).all()
    assert receipt["read"]["skintemp"] == dict(cells_changed=3, largest_change=2.0, units="K")
    assert receipt["read"]["tslb"]["cells_changed"] == 3 and receipt["read"]["smois"]["cells_changed"] == 0
    assert receipt["kept_from_the_forecast"] == {}


def test_an_analysis_that_leaves_the_ground_alone_moves_no_word_of_it(tmp_path):
    native = Pools()
    receipt = lay_native_ground(native, LAYOUT, analysis(tmp_path / "an.nc"))
    assert native.written == []
    assert {row["cells_changed"] for row in receipt["read"].values()} == {0}


def test_what_the_file_does_not_hold_is_named_and_goes_on(tmp_path, capsys):
    native = Pools()
    path = analysis(tmp_path / "an.nc", leave_out=("tslb", "smois", "sh2o"), skin=warmer()["skin"])
    receipt = lay_native_ground(native, LAYOUT, path)
    assert native.written == ["skintemp"]
    assert receipt["kept_from_the_forecast"] == {name: "not in the analysis file" for name in ("smois", "sh2o", "tslb")}
    said = capsys.readouterr().out
    assert "skintemp at 3 cells" in said and "from the forecast: sh2o, smois, tslb" in said


def backend(cells=None, layers=LAYERS, gfs=False):
    pick = slice(None) if cells is None else cells
    names = dict(skintemp="tsk")
    arrays = {f"fields/{names.get(name, name)}": np.ascontiguousarray(own(name, layers)[..., pick])[..., None, :]
              for name in GROUND_FIELDS}
    return {"seam": {"arrays": arrays, "scalars": {"gfs_v17_host": {}} if gfs else {}}}


def test_every_rank_of_the_other_route_gets_its_own_columns(tmp_path):
    change = warmer()
    ranks = [(np.arange(0, 7)), np.arange(11, 3, -1)]            # halos overlap: cells 4, 5, 6 are on both
    states = [backend(cells) for cells in ranks]
    receipt = lay_backend_ground(list(zip(states, ranks)), analysis(tmp_path / "an.nc", **change), VALID)
    for state, cells in zip(states, ranks):
        arrays = state["seam"]["arrays"]
        np.testing.assert_array_equal(arrays["fields/tsk"][0], (own("skintemp") + change["skin"])[cells])
        np.testing.assert_array_equal(arrays["fields/tslb"][:, 0], (own("tslb") + change["soil"])[:, cells])
    assert receipt["read"]["skintemp"]["cells_changed"] == 3, "a halo cell counts once"


def test_nine_levels_bring_their_change_to_four_soil_layers(tmp_path):
    """The background of a four-layer land surface holds nine levels; as shipped its soil never came back."""
    state = backend(layers=4)
    receipt = lay_backend_ground([(state, None)], analysis(tmp_path / "an.nc", **warmer()), VALID)
    soil = state["seam"]["arrays"]["fields/tslb"][:, 0] - own("tslb", 4)
    # 1.5, 1.0 and 0.5 K at 0, 1 and 4 cm and nothing at 10 cm: 0.5 K in the mean of the top 10 cm.
    np.testing.assert_allclose(soil[:, 3], [0.5, 0.0, 0.0, 0.0], atol=3e-5)
    assert np.flatnonzero(soil.any(axis=0)).tolist() == [3, 4, 7] and receipt["read"]["tslb"]["cells_changed"] == 3
    np.testing.assert_allclose(_layer_means(RUC_NINE_LEVEL_DEPTHS_M, NOAH_LAYERS_M).sum(axis=1), 1.0)
    # A column with a slope goes to nine levels and back without a changed word.
    slope = np.linspace(280.0, 291.0, 48, dtype=np.float32).reshape(4, 12)
    np.testing.assert_array_equal(_four_layers(interim_soil_levels(slope), slope), slope)


def test_soil_on_other_layers_and_gfs_land_go_on_and_are_named(tmp_path):
    path = analysis(tmp_path / "an.nc", **warmer())
    state = backend(layers=4)
    receipt = lay_backend_ground([(state, None)], path, VALID)
    assert receipt["kept_from_the_forecast"]["smois"] == "9 soil layers in the analysis file, 4 in this land surface"
    np.testing.assert_array_equal(state["seam"]["arrays"]["fields/smois"][:, 0], own("smois", 4))
    assert state["seam"]["arrays"]["fields/tsk"].max() == 290.0
    state = backend(gfs=True)
    receipt = lay_backend_ground([(state, None)], path, VALID)
    assert receipt["read"] == {} and set(receipt["kept_from_the_forecast"]) == set(GROUND_FIELDS)


def test_the_native_restart_lays_it_in_after_its_own_land(tmp_path, monkeypatch):
    """CheckpointRoute restores the checkpoint's land first; the analysis's words come after it, once."""
    from woof.hex.mpasphys import checkpoint_v842, moving_v842
    native = Pools()
    monkeypatch.setattr(moving_v842.MovingRoute, "restore_physics", lambda self, session, layout, weights, mesh: {"fields": 1})
    route = checkpoint_v842.CheckpointRoute(fixed_mesh=True)
    session = SimpleNamespace(native=native)
    assert route.restore_physics(session, LAYOUT, None, None) == {"fields": 1}
    assert native.written == [] and route.ground_receipt is None
    route.da_analysis, route.analysis_file = True, str(analysis(tmp_path / "an.nc", **warmer()))
    route.restore_physics(session, LAYOUT, None, None)
    assert sorted(native.written) == ["skintemp", "tslb"]
    assert route.ground_receipt["read"]["tslb"]["largest_change"] == 1.5


def moister():
    """The lowest air before and after an analysis that adds 2 g/kg at three cells, and RUC's skin and wetness there."""
    before = np.full(CELLS, 0.006, np.float32)
    after = before.copy()
    after[[2, 5, 8]] += np.float32(0.002)
    wetness = np.linspace(0.0, 1.0, CELLS, dtype=np.float32)
    return before, after, np.full(CELLS, 0.0065, np.float32), wetness


def ruc_pools(skin, wetness):
    native = Pools()
    native.words.update(qvg=np.append(skin, np.float32(-999.0)), mavail=np.append(wetness, np.float32(-999.0)))
    fields = LAYOUT.fields + [dict(name=name, pool="diag_physics", pool_name=name, nlevels=1) for name in ("qvg", "mavail")]
    return native, SimpleNamespace(configs=LAYOUT.configs, dimensions=LAYOUT.dimensions, fields=fields)


def test_rucs_skin_vapour_follows_the_air_the_analysis_changed(tmp_path, monkeypatch):
    # As shipped, 2 g/kg more in the lowest air over dry ground cooled the skin by 1.7 C in the first step.
    from woof.hex.mpasphys import checkpoint_v842, moving_v842
    before, after, skin, wetness = moister()
    native, layout = ruc_pools(skin, wetness)
    monkeypatch.setattr(moving_v842.MovingRoute, "restore_physics", lambda self, session, layout, weights, mesh: {"fields": 1})
    route = checkpoint_v842.CheckpointRoute(fixed_mesh=True)
    route.da_analysis, route.analysis_file = True, str(analysis(tmp_path / "an.nc", vapour=after))
    route.carrier = dict(scalar_names=["qv", "qc"], state=dict(scalars=np.stack([np.stack([before, before * 0])] * 2)))
    route.restore_physics(SimpleNamespace(native=native, config=SimpleNamespace(mode="correct")), layout, None, None)
    np.testing.assert_allclose(native.words["qvg"][:CELLS], skin + (1.0 - wetness) * (after - before), rtol=1e-6)
    untouched = np.flatnonzero(after == before)
    np.testing.assert_array_equal(native.words["qvg"][untouched], skin[untouched])
    assert native.words["qvg"][CELLS] == -999.0 and native.written == ["qvg"]
    assert route.ground_receipt["skin_vapour"]["cells_changed"] == 3
    native, _ = ruc_pools(skin, wetness)                         # exact mode keeps MPAS-A's
    route.restore_physics(SimpleNamespace(native=native, config=SimpleNamespace(mode="exact")), layout, None, None)
    assert native.written == []


def test_the_other_route_moves_rucs_skin_vapour_on_every_rank(tmp_path):
    before, after, skin, wetness = moister()
    ranks = [np.arange(0, 7), np.arange(11, 3, -1)]
    states = [backend(cells) for cells in ranks]
    for state, cells in zip(states, ranks):
        state["seam"]["arrays"].update({"fields/qvg": skin[cells][None], "fields/mavail": wetness[cells][None]})
    receipt = lay_backend_ground(list(zip(states, ranks)), analysis(tmp_path / "an.nc", vapour=after), VALID,
                                 [before[cells] for cells in ranks])
    for state, cells in zip(states, ranks):
        np.testing.assert_allclose(state["seam"]["arrays"]["fields/qvg"][0],
                                   (skin + (1.0 - wetness) * (after - before))[cells], rtol=1e-6)
    assert receipt["skin_vapour"]["cells_changed"] == 3

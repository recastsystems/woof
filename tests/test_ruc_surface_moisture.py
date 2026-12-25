"""RUC's surface level starts as dry as HRRR's own when the source has soil layers (ruc_soil.surface_moisture).

THE BREAKAGE THIS PREVENTS: GFS, ECMWF and ERA5 have no soil water at 0 m, and real.exe's line through the two top layers put 90 to
140 % too much there over dry ground, which bare ground evaporates from.
"""
import numpy as np
import pytest

from woof.ingest.ruc_soil import preprocess_land_surface_soil, preprocess_ruc_soil, remap_soil_to_ruc_levels, surface_moisture

_EDGES = np.array([0, .005, .025, .07, .2, .45, .8, 1.3, 2.3, 3.0])
#: Share of each RUC level in GFS's four layers.
LAYERS = np.array([[max(0.0, min(b, hi) - max(a, lo)) / (b - a) for lo, hi in zip(_EDGES, _EDGES[1:])]
                   for a, b in ((0, .1), (.1, .4), (.4, 1), (1, 2))])
#: (STAS class, water at RUC's nine levels, skin): means of HRRR columns of 15 June 2025 18Z and 20 August 2026 16Z.
HRRR = [(6, (0.0619, 0.1389, 0.1401, 0.1407, 0.1414, 0.1483, 0.1864, 0.1953, 0.2059), 310.2),
        (3, (0.0965, 0.1629, 0.1678, 0.1689, 0.1657, 0.1596, 0.1802, 0.1806, 0.1886), 304.5),
        (4, (0.2950, 0.2998, 0.2989, 0.2890, 0.2516, 0.2132, 0.2459, 0.2459, 0.2443), 299.3)]
OWN = np.array([row[1] for row in HRRR], np.float32).T
SOIL = np.array([[row[0] for row in HRRR]])


def _fields():
    fields = {"LANDSEA": np.ones((1, 3)), "SKINTEMP": np.array([[row[2] for row in HRRR]]), "TMN": np.full((1, 3), 290.0),
              "SNOW": np.zeros((1, 3)), "SNOWH": np.zeros((1, 3))}
    for name, water in zip(("000010", "010040", "040100", "100200"), LAYERS @ OWN):
        fields["GFS_ST" + name], fields["GFS_SM" + name] = np.full((1, 3), 295.0), water[None]
    return fields


def test_hrrrs_own_surface_comes_back_from_four_layers(monkeypatch):
    state = preprocess_ruc_soil(_fields(), soil_type=SOIL)
    water = state.soil_moisture[:, 0]
    np.testing.assert_allclose(water[1:5] / OWN[1:5], 1.0, atol=0.06)
    np.testing.assert_allclose(water[0] / OWN[0], 1.0, atol=0.3)          # the dry loam was 2.2 times HRRR's
    np.testing.assert_array_equal(state.liquid_moisture, state.soil_moisture)
    assert state.surface_moisture["land_cells"] == 3
    monkeypatch.setattr("woof.wrf_exact.ENABLED", True)
    exact = preprocess_ruc_soil(_fields(), soil_type=SOIL)
    assert exact.soil_moisture[0, 0, 0] / OWN[0, 0] > 2.0 and exact.surface_moisture == {}
    np.testing.assert_array_equal(exact.soil_moisture[1:], state.soil_moisture[1:])


def test_the_share_follows_the_ground_and_never_undercuts_its_least_water():
    from woof.ingest.land_state import _hydraulics, load_rules
    for soil in (1, 6, 12):
        _, field, least, _ = (float(v[0]) for v in _hydraulics(load_rules(), "ruc", np.array([soil])))
        place = np.array([0.0, 0.3, 0.6, 0.9, 1.1])
        water = np.repeat((least + place * (field - least))[None], 9, 0)
        got, _ = surface_moisture(water, soil_type=np.full(5, soil), land=np.ones(5, bool))
        np.testing.assert_allclose(got[0], np.maximum(least, np.array([0.5, 0.5, 0.75, 1.0, 1.0]) * water[1]))
        np.testing.assert_array_equal(got[1:], water[1:])


@pytest.mark.parametrize("change", ("water", "no soil", "six levels", "no soil class"))
def test_what_the_rule_leaves_alone(change):
    water = np.full((6 if change == "six levels" else 9, 2), 0.1, np.float32)
    soil = None if change == "no soil class" else np.array([14, 14] if change == "no soil" else [6, 6])
    got, receipt = surface_moisture(water, soil_type=soil, land=np.zeros(2, bool) if change == "water" else np.ones(2, bool))
    np.testing.assert_array_equal(got, water)
    assert receipt == {}


def test_real_exes_own_adjustment_keeps_its_own_surface():
    common = dict(sf_surface_physics=3, soil_type=SOIL)
    adjusted = preprocess_land_surface_soil(_fields(), flag_sm_adj=1, **common)
    assert "surface_moisture" not in adjusted.land_state
    assert preprocess_land_surface_soil(_fields(), **common).land_state["surface_moisture"]["land_cells"] == 3


def test_a_ruc_child_of_a_noah_parent_takes_it(monkeypatch):
    from woof.offline_child import noah_soil_onto_ruc_levels
    fields = {"TSLB": np.full((4, 1, 3), 295.0, np.float32), "SMOIS": (LAYERS @ OWN)[:, None].astype(np.float32),
              "TSK": np.full((1, 3), 300.0, np.float32), "TMN": np.full((1, 3), 290.0, np.float32),
              "LANDMASK": np.ones((1, 3), np.float32), "ISLTYP": SOIL.astype(np.float32)}
    child = lambda: noah_soil_onto_ruc_levels(fields, parent_zs_m=None, num_soil_layers=9)["SMOIS"]
    np.testing.assert_allclose(child()[0, 0] / OWN[0], 1.0, atol=0.3)
    monkeypatch.setattr("woof.wrf_exact.ENABLED", True)
    plain = remap_soil_to_ruc_levels(source_temperature=fields["TSLB"], source_moisture=fields["SMOIS"], source_levels_cm=np.array([5, 25, 70, 150]),
                                     source_geometry="layers", skin_temperature=fields["TSK"], deep_temperature=fields["TMN"], landmask=fields["LANDMASK"])
    np.testing.assert_array_equal(child(), plain.soil_moisture)

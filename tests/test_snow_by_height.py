"""Snow of a coarse source is placed by height where its neighbouring points disagree."""
import numpy as np
import pytest

from woof.ingest.snow_by_height import ground_by_height, snow_by_height

#: One glacier point (400 mm, 3000 m) and three bare ones, each with a quarter of the weight: the average is 100 mm.
POINTS = {"point_snow": [400.0, 0.0, 0.0, 0.0], "point_height": [3000.0, 2000.0, 1500.0, 1400.0],
          "point_soil_c": [0.0, 12.0, 15.0, 18.0], "point_land": [True, True, True, True]}


def place(height, snow=100.0, ice=False, **points):
    four = {name: np.array(values)[:, None] for name, values in {**POINTS, **points}.items()}
    return float(snow_by_height([snow], height=[height], land_ice=[ice], **four)[0])


@pytest.mark.parametrize("height, expected", [(300, 0), (2000, 0), (2250, 25), (2500, 50), (3000, 100), (3500, 100)])
def test_a_glacier_points_snow_stays_at_its_height(height, expected):
    """None up to the highest bare point (2000 m), all from the snowy point (3000 m), linear in height between."""
    assert place(height) == pytest.approx(expected)


@pytest.mark.parametrize("name, points", [
    ("all four points have snow", {"point_snow": [400.0, 10.0, 20.0, 30.0]}),
    ("no point has 10 mm", {"point_snow": [9.9, 0.0, 4.0, 0.0]}),
    ("the snowy point is the lower one", {"point_height": [1000.0, 2000.0, 1500.0, 1400.0]}),
    ("they stand 100 m apart", {"point_height": [2100.0, 2000.0, 1500.0, 1400.0]}),
    ("winter: the bare ground is at 5 C", {"point_soil_c": [0.0, 5.0, 4.0, 6.0]}),
    ("no land point", {"point_land": [False] * 4})])
def test_the_average_stays_where_height_does_not_explain_it(name, points):
    assert place(300, **points) == 100.0


def test_the_rule_comes_in_gradually():
    assert place(300, point_height=[2200.0, 2000.0, 1500.0, 1400.0]) == pytest.approx(50)     # 200 m apart: half
    assert place(300, point_soil_c=[0.0, 6.0, 7.5, 9.0]) == pytest.approx(50)                 # bare ground at 7.5 C: half


def test_land_ice_keeps_its_snow():
    assert place(300, ice=True) == 100.0


def test_sea_and_lake_points_take_no_part():
    """The highest "bare" point is water with no values: 1500 m is then the highest bare ground. 400 mm over 3 points."""
    points = {"point_land": [True, False, True, True], "point_height": [3000.0, np.nan, 1500.0, 1400.0],
              "point_snow": [400.0, np.nan, 0.0, 0.0], "point_soil_c": [0.0, np.nan, 15.0, 18.0]}
    assert [place(z, snow=400 / 3, **points) for z in (1500, 2250, 3000)] == pytest.approx([0, 200 / 3, 400 / 3])


def test_a_land_point_without_a_value_is_refused():
    with pytest.raises(ValueError, match="no snow, height or soil temperature"):
        place(300, point_snow=[400.0, np.nan, 0.0, 0.0])


def ground(height, weight=(0.25, 0.25, 0.25, 0.25), **points):
    """Skin temperature: -2 C on the glacier at 3000 m; 13, 16.25 and 16.9 C at the bare points."""
    four = {**{name: POINTS[name] for name in ("point_snow", "point_height", "point_land")},
            "point_value": [-2.0, 13.0, 16.25, 16.9], "weight": weight, **points}
    return float(ground_by_height(height=height, **{k: np.array(v)[:, None] for k, v in four.items()})[0])


def test_the_ground_of_a_cleared_cell_comes_from_the_bare_points():
    """Moved to 1000 m at 6.5 C per km each bare point gives 19.5 C; the glacier's -2 C takes no part."""
    assert ground(1000) == pytest.approx(19.5)
    assert ground(2000) == pytest.approx(13.0)
    assert ground(1000, weight=(1.0, 0.0, 0.0, 0.0)) == pytest.approx(19.5)                  # the cell at the glacier point
    assert ground(1000, point_value=[-2.0, 12.0, 16.25, 16.9], weight=(0.2, 0.4, 0.2, 0.2)) == pytest.approx(19.0)


def test_water_points_give_no_ground_temperature():
    points = {"point_land": [True, False, True, True], "point_height": [3000.0, np.nan, 1500.0, 1400.0],
              "point_snow": [400.0, np.nan, 0.0, 0.0], "point_value": [-2.0, np.nan, 16.25, 16.9]}
    assert ground(1000, **points) == pytest.approx(19.5)
    assert np.isnan(ground(1000, point_land=[False] * 4))

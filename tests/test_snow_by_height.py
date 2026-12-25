"""Snow of a coarse source is placed by height where its neighbouring points disagree."""
import numpy as np
import pytest

from woof.ingest.snow_by_height import (beside_a_glacier, glacier_marks, ground_by_height, highest_mark, marks_by_height,
                                          snow_beside_glaciers, snow_by_height, warm_beside_glaciers)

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
    ("winter: the bare ground is at 5 C", {"point_soil_c": [0.0, 5.0, 4.0, 6.0]}),
    ("no land point", {"point_land": [False] * 4})])
def test_the_average_stays_where_the_points_agree_or_the_ground_is_cold(name, points):
    assert place(300, **points) == 100.0


@pytest.mark.parametrize("bare", [1950.0, 2350.0])
def test_snow_fades_over_300_m_where_a_bare_point_is_nearly_as_high_or_higher(bare):
    """The snowy point stands at 2000 m. The highest bare one is 50 m lower, or higher."""
    points = {"point_height": [2000.0, bare, 1500.0, 1400.0]}
    assert [place(z, **points) for z in (300, 1700, 1850, 2000, 2500)] == pytest.approx([0, 0, 50, 100, 100])


def test_the_rule_comes_in_gradually_as_the_ground_warms():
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


def test_points_that_touch_a_glacier_mark_count_with_it():
    """A mark on the grid's first longitude reaches the last one only where the grid goes round; water never counts."""
    snow, land = np.zeros((6, 5)), np.ones((6, 5), bool)
    snow[0, 2], land[1, 2] = 10000.0, False
    def beside_a_glacier_of(snow, around):
        return beside_a_glacier(glacier_marks(snow, land, np.zeros_like(snow), around=around), land, around=around)

    beside = beside_a_glacier_of(snow, True)
    assert sorted(zip(*np.nonzero(beside))) == [(0, 1), (0, 2), (0, 3), (1, 1), (1, 3), (5, 1), (5, 2), (5, 3)]
    assert not beside_a_glacier_of(snow, False)[5].any()
    assert not beside_a_glacier_of(np.where(snow > 0, 999.0, 0.0), True).any()


def test_a_small_glacier_is_a_mark_and_deep_winter_snow_is_not():
    """1184 mm among 43 mm is a glacier in a part of its cell; 2000 mm among 500 mm is a snowy range."""
    land = np.ones((5, 5), bool)

    def middle(value, round_it, **options):
        snow = np.full((5, 5), round_it)
        snow[2, 2] = value
        return bool(glacier_marks(snow, options.get("land", land), np.zeros_like(snow), around=False)[2, 2])

    assert middle(1184.0, 43.0) and not middle(2000.0, 500.0) and not middle(900.0, 0.0) and middle(3000.0, 2500.0)
    alone = np.zeros((5, 5), bool)
    alone[2, 2] = True
    assert not middle(1184.0, 0.0, land=alone) and middle(3000.0, 0.0, land=alone)
    # On the grid's first longitude the neighbours over the seam count only where the grid goes round.
    snow = np.zeros((6, 3))
    snow[0, 1], snow[1, :], snow[5, :] = 1500.0, 400.0, 100.0
    land, height = np.ones((6, 3), bool), np.zeros((6, 3))
    assert glacier_marks(snow, land, height, around=True)[0, 1] and not glacier_marks(
        np.where(snow == 100.0, 400.0, snow), land, height, around=True)[0, 1]


@pytest.mark.parametrize("name, marked, changes", [
    ("a small glacier two points from a whole one", True, {}),
    ("the whole one over the seam of a grid that goes round", True, {"mark": (5, 2), "point": (1, 2)}),
    ("less than 300 mm", False, {"mm": 299.0}),
    ("three points from it", False, {"mark": (0, 2), "point": (3, 2)}),
    ("no whole glacier near, as in the Cascades", False, {"mark_mm": 2900.0}),
    ("real deep snow: a neighbour as high holds a fifth as much", False, {"other_mm": 195.0}),
    ("the neighbour with that much stands 301 m lower", True, {"other_mm": 195.0, "other_m": 3699.0}),
    ("the neighbour with that much is three points off", True, {"other_mm": 195.0, "other": (5, 4)}),
    ("every clear neighbour stands lower", False, {"ground_m": 3000.0, "other_m": 3000.0}),
])
def test_a_small_glacier_near_a_whole_one_is_judged_by_the_clear_points_as_high(name, marked, changes):
    """955 mm two points from a glacier of 4039 mm among 12 mm: ECMWF's Karakoram at 36.00 N, 81.25 E, 15 Mar 2026."""
    case = {"mm": 955.0, "point": (2, 2), "mark": (0, 2), "mark_mm": 4039.0, "other": (4, 4), "other_mm": 12.0, "other_m": 4000.0,
            "ground_m": 4000.0, **changes}
    snow, height = np.full((7, 5), 12.0), np.full((7, 5), case["ground_m"])
    if case["mark"][0] == 5:
        snow, height = snow[:6], height[:6]
    snow[case["other"]], height[case["other"]] = case["other_mm"], case["other_m"]
    snow[case["mark"]], snow[case["point"]], height[case["point"]] = case["mark_mm"], case["mm"], 4000.0
    marks = glacier_marks(snow, np.ones(snow.shape, bool), height, around=True)
    assert marks[case["mark"]] and bool(marks[case["point"]]) is marked and marks.sum() == 1 + marked, name


@pytest.mark.parametrize("stand_in_mm, soil_c, beside, ice, expected", [
    (0.0, 12.0, True, False, 0.0), (40.0, 12.0, True, False, 40.0), (40.0, -9.0, True, False, 40.0), (0.0, 3.5, True, False, 10.0),
    (0.0, 2.0, True, False, 20.0), (9000.0, 12.0, True, False, 2500.0), (0.0, 12.0, False, False, 2500.0),
    (0.0, 12.0, True, True, 2500.0)])
def test_a_cell_beside_a_glacier_takes_the_clear_points_snow(stand_in_mm, soil_c, beside, ice, expected):
    """2500 mm is a quarter of ten metres of ice. Land ice and other cells keep it, none gains snow, and on cold ground
    the cell keeps 20 mm."""
    def of_a_cell_at(height, by_height=True):
        return float(snow_beside_glaciers(
            [2500.0], beside=[beside], land_ice=[ice], point_land=np.ones((4, 1), bool), mark_height=[1200.0], height=[height],
            point_snow=np.full((4, 1), stand_in_mm), weight=np.full((4, 1), 0.25), by_height=[by_height],
            warm=warm_beside_glaciers(np.full((4, 1), soil_c), np.ones((4, 1), bool)))[0])

    assert of_a_cell_at(1199.0) == of_a_cell_at(1199.0, by_height=False) == pytest.approx(expected)
    assert of_a_cell_at(1200.0) == 2500.0                                        # as high as the glacier: the ice stays
    # ... unless the mark's height says nothing: then it stays as far as the ground is warm.
    warm = min(max((soil_c - 2.0) / 3.0, 0.0), 1.0)
    assert of_a_cell_at(1200.0, by_height=False) == pytest.approx(2500.0 * warm + expected * (1.0 - warm))


@pytest.mark.parametrize("name, counts, changes", [
    ("a glacier above all that lies round it", True, {}),
    ("bare ground as high next to it", False, {"next_m": 4922.0}),
    ("bare ground a metre lower", True, {"next_m": 4921.0}),
    ("snow on the ground as high", True, {"next_m": 4922.0, "next_mm": 10.0}),
    ("the point as high is water", True, {"next_m": 4922.0, "next_land": False}),
    ("a small glacier", False, {"mm": 955.0}),
])
def test_the_height_of_a_mark_counts_unless_ground_as_high_next_to_it_is_bare(name, counts, changes):
    """4039 mm at 4922 m: ECMWF's Karakoram at 36.00 N, 81.75 E, 15 Mar 2026, with 4 mm on the next point at 5089 m."""
    case = {"mm": 4039.0, "next_m": 4000.0, "next_mm": 0.0, "next_land": True, **changes}
    snow, height, land, marks = np.zeros((5, 5)), np.full((5, 5), 4000.0), np.ones((5, 5), bool), np.zeros((5, 5), bool)
    snow[2, 2], height[2, 2], marks[2, 2] = case["mm"], 4922.0, True
    snow[3, 3], height[3, 3], land[3, 3] = case["next_mm"], case["next_m"], case["next_land"]
    height[0, 2] = 6000.0                                                        # bare and higher, but not next to it
    found = marks_by_height(marks, snow, land, height, around=False)
    assert bool(found[2, 2]) is counts and found.sum() == counts and marks[2, 2], name


def test_the_highest_mark_is_taken_over_whole_marks_on_land():
    height = [[900.0], [1400.0], [2000.0], [np.nan]]
    assert highest_mark([[True], [True], [False], [False]], height).tolist() == [1400.0]
    assert highest_mark([[False]] * 4, height).tolist() == [np.inf]

"""Snow of a coarse source placed by height between source points that disagree.

A global analysis holds a glacier or the last snow of a range in single points: ECMWF's open data of 7 July 2026 06Z has
442 mm of snow water at 7.5 E, 46.0 N (3009 m) and none at most points round it. The four-point average spreads such a
point over every cell between it and its neighbours, and a land model takes a cell as snow covered from 10 mm, so whole
valleys started under snow in July. Here those cells keep the average only as far as their height allows:

* at or above the lowest snowy point: the average, unchanged;
* below it the snow fades, linear in height, to none at the highest bare point of the four, or 300 m below the snowy
  point where a bare one stands closer to its height or above it.

The rule never adds snow. It leaves a cell alone where its four points agree (all snowy or all bare), where the ground
at the bare points is cold, and on land ice.

The same average carried the snowy points' skin and soil temperature. A cell that loses its snow takes them from the
bare points instead (``ground_by_height``), in the measure in which it loses the snow: one that keeps a quarter of it
keeps a quarter of the averaged temperature. Both engines use these functions and these numbers.

ERA5 marks a glacier with 10 m of snow water, and so did ECMWF's open data until May 2026. On a 0.25 degree grid the marks
are interpolated from the model's own, so the points beside a glacier hold metres of ice that no height explains. Those
points take no part (``glacier_marks``, ``beside_a_glacier``): the nearest land point clear of the marks stands in for
each, with its snow, height and temperature, and ``snow_beside_glaciers`` gives the cell their average. A cell at or above
the highest mark among its own four points keeps the ice: that high the observed July maps have snow in most places. In
winter it does so only where the height of a mark says something (``marks_by_height``).

On cold ground a cell beside a glacier keeps some snow even if the stand-ins have none: they can lie far off, and much
lower. Of 4,643 such cells round Iceland's, Alaska's, the Alps' and the Karakoram's glaciers on three winter days 2,919
(63 %) have snow on the IMS snow maps. They keep ``WINTER_MM``, which RUC holds to cover 62 % of a cell.
"""
from __future__ import annotations

import numpy as np

#: Snow water (mm) from which a point, like a cell, counts as snow covered: real.exe's SNOWC threshold.
COVERED_MM = 10.0
#: The least height (m) below the lowest snowy point over which the snow fades to none.
FADE_M = 300.0
#: Top-layer soil temperature (C), the plain mean of the bare points: at or below the first number the rule does not act
#: (winter: snow lies at any height), from the second it acts in full, linear between.
BARE_GROUND_C = (5.0, 10.0)
#: Snow water (mm) of a point from which it counts as a glacier mark, whole or in part.
GLACIER_MM = 3000.0
#: A point also counts as one from this much on if it has more than so many times the median of its land neighbours: a
#: small glacier that fills a part of its cell. Deep winter snow has neighbours like itself.
PART_GLACIER = (1000.0, 5.0)
#: Close to a point of GLACIER_MM less will do: from this much on, if it has more than so many times the most that any
#: point round it holds that is clear of the marks and stands as high. Deep winter snow has a neighbour with its like.
SMALL_GLACIER = (300.0, 5.0)
#: A point stands as high as another if it is not lower by more than this (m).
SAME_GROUND_M = 300.0
#: As BARE_GROUND_C, for the points that stand in beside a glacier: at or below it a cell keeps WINTER_MM and its own ground.
GLACIER_GROUND_C = (2.0, 5.0)
#: Snow water (mm) that a covered cell beside a glacier keeps on cold ground where the stand-ins have less.
WINTER_MM = 20.0
#: K per m: both engines' starts move skin and soil temperature from the source's terrain to their own with it.
LAPSE = 0.0065


def snow_by_height(snow, *, point_snow, point_height, point_soil_c, point_land, height, land_ice):
    """Snow water (mm) of land cells with the source's four-point average corrected by height.

    ``snow`` (cells) is the average the start already has, taken over the land points among the four. ``point_*``
    (4, cells) are those four points of the source: snow water (mm), terrain height (m), top-layer soil temperature (C)
    and whether the point is land. ``height`` (m) is the cell's own terrain and ``land_ice`` marks the land-use map's
    ice. Sea and lake points take no part, and their values are not read. A cell with no land point keeps ``snow``.
    """
    snow, height = np.asarray(snow, dtype=np.float64), np.asarray(height, dtype=np.float64)
    land = np.asarray(point_land, dtype=bool)
    water = np.where(land, point_snow, 0.0)
    if not (np.isfinite(water).all() and np.isfinite(np.where(land, point_height, 0.0)).all()
            and np.isfinite(np.where(land, point_soil_c, 0.0)).all()):
        raise ValueError("a land point of the source has no snow, height or soil temperature")
    snowy, bare = land & (water >= COVERED_MM), land & (water < COVERED_MM)
    differ = snowy.any(axis=0) & bare.any(axis=0) & ~np.asarray(land_ice, dtype=bool)
    top_bare = np.where(bare, point_height, -np.inf).max(axis=0)
    low_snowy = np.where(snowy, point_height, np.inf).min(axis=0)
    low_snowy = np.where(differ, low_snowy, 0.0)
    fade = np.maximum(low_snowy - np.where(differ, top_bare, 0.0), FADE_M)
    ground = np.where(bare, point_soil_c, 0.0).sum(axis=0) / np.maximum(bare.sum(axis=0), 1)
    act = _ramp(ground, BARE_GROUND_C)
    share = np.clip(1.0 - (low_snowy - height) / fade, 0.0, 1.0)
    return np.where(differ, snow * (1.0 - act * (1.0 - share)), snow)


def glacier_marks(snow, land, height, *, around):
    """Land points of the source grid (longitude, latitude) whose snow water is a glacier's ice, whole or in part.

    ``GLACIER_MM`` and ``PART_GLACIER`` judge every point. A point up to two from one of ``GLACIER_MM`` that touches no
    mark is judged by ``SMALL_GLACIER`` too: against the land points up to two from it that are clear of the marks and, by
    the source's terrain ``height`` (m), not lower than it by more than ``SAME_GROUND_M``. Without one it keeps its snow.
    ``around``: the grid's last longitude is the first one's neighbour.
    """
    land = np.asarray(land, dtype=bool)
    snow, height = (np.where(land, values, np.nan) for values in (snow, height))
    water = np.nan_to_num(snow)
    whole = land & (water >= GLACIER_MM)
    marks = whole.copy()
    least, times = PART_GLACIER
    point = np.nonzero(land & ~marks & (water >= least))
    marks[point] = snow[point] > times * _of_points(np.nanmedian, _points_round(snow, point, 1, around))
    least, times = SMALL_GLACIER
    anywhere = np.ones_like(land)
    beside = beside_a_glacier(marks, anywhere, around=around)
    for _ in range(2):
        whole = beside_a_glacier(whole, anywhere, around=around)
    point = np.nonzero(whole & land & ~beside & (water >= least))
    near = _points_round(np.where(beside, np.nan, snow), point, 2, around)
    near[~(_points_round(height, point, 2, around) >= height[point] - SAME_GROUND_M)] = np.nan
    marks[point] = snow[point] > times * _of_points(np.nanmax, near)
    return marks


def _points_round(values, point, reach, around):
    """``values`` of the grid at the points up to ``reach`` from each ``point``, itself left out (near, point); NaN off it."""
    east, north = point
    steps = [(i, j) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1) if (i, j) != (0, 0)]
    to_east, to_north = east + np.array([[i] for i, _ in steps]), north + np.array([[j] for _, j in steps])
    inside = (to_north >= 0) & (to_north < values.shape[1]) & (around | ((to_east >= 0) & (to_east < values.shape[0])))
    return np.where(inside, values[to_east % values.shape[0], np.clip(to_north, 0, values.shape[1] - 1)], np.nan)


def _of_points(measure, near):
    """``measure`` over the points (near, point) that have a value; infinite where none has: nothing to judge by."""
    none = np.isnan(near).all(axis=0)
    return np.where(none, np.inf, measure(np.where(none, 0.0, near), axis=0))


def beside_a_glacier(marks, land, *, around):
    """Land points of the source grid (longitude, latitude) that are a glacier mark or touch one, corners included."""
    near = np.asarray(marks, dtype=bool)
    north_south = near.copy()
    north_south[:, 1:] |= near[:, :-1]
    north_south[:, :-1] |= near[:, 1:]
    near = north_south.copy()
    near[1:] |= north_south[:-1]
    near[:-1] |= north_south[1:]
    if around:
        near[0] |= north_south[-1]
        near[-1] |= north_south[0]
    return near & np.asarray(land, dtype=bool)


def marks_by_height(marks, snow, land, height, *, around):
    """The glacier marks of the source grid (longitude, latitude) whose height says from where up their ice lies in winter.

    Not a small glacier's (below the 1000 mm of ``PART_GLACIER``): points as high as it hold little. And not a mark's
    with a bare land point (below ``COVERED_MM``) touching it that stands as high or higher. In summer a coarse analysis
    has bare points at heights that the snow maps show covered, so there every mark's height counts.
    """
    land, snow, height = np.asarray(land, dtype=bool), np.nan_to_num(snow), np.asarray(height, dtype=np.float64)
    marks = np.asarray(marks, dtype=bool) & (snow >= PART_GLACIER[0])
    point = np.nonzero(marks)
    bare = _points_round(np.where(land & (snow < COVERED_MM), height, np.nan), point, 1, around)
    marks[point] = ~(bare >= height[point]).any(axis=0)
    return marks


def highest_mark(point_mark, point_height):
    """Height (m) of the highest glacier mark among each cell's own four points (4, cells); infinite without one."""
    mark = np.asarray(point_mark, dtype=bool)
    return np.where(mark.any(axis=0), np.where(mark, point_height, -np.inf).max(axis=0), np.inf)


def average_of_points(values, *, point_land, weight):
    """The four-point average (cells) of ``values`` (4, cells) over the land points; zero without one."""
    part = np.where(np.asarray(point_land, dtype=bool), np.maximum(weight, 1e-6), 0.0)
    return (part * np.where(point_land, values, 0.0)).sum(axis=0) / np.maximum(part.sum(axis=0), 1e-6)


def warm_beside_glaciers(point_soil_c, point_land):
    """How far (0 to 1, cells) the ground at the points that stand in beside a glacier is warm (``GLACIER_GROUND_C``)."""
    land = np.asarray(point_land, dtype=bool)
    return _ramp(np.where(land, point_soil_c, 0.0).sum(axis=0) / np.maximum(land.sum(axis=0), 1), GLACIER_GROUND_C)


def snow_beside_glaciers(snow, *, beside, mark_height, by_height, height, point_snow, point_land, weight, warm, land_ice):
    """Snow water (mm) of cells without the glacier marks among their four points.

    ``beside`` (cells) says that a cell has such a point; ``point_*`` (4, cells) are the four points with the stand-ins
    in place. The snow becomes their average where that is less: a mark says that there is a glacier, not how much snow
    lies round it. Where the ground is not ``warm`` (``warm_beside_glaciers``) a cell keeps up to ``WINTER_MM``.
    Land ice keeps its snow, and so does a cell whose own terrain (``height``, m) reaches ``mark_height`` (``highest_mark``):
    in every season where one of its points is a mark ``by_height`` (cells, ``marks_by_height``), else as far as it is warm.
    """
    snow, land, warm = np.asarray(snow, dtype=np.float64), np.asarray(point_land, dtype=bool), np.asarray(warm, dtype=np.float64)
    act = np.asarray(beside, dtype=bool) & ~np.asarray(land_ice, dtype=bool) & land.any(axis=0)
    keeps = np.where(np.asarray(height, dtype=np.float64) >= mark_height, np.where(by_height, 1.0, warm), 0.0)
    least = np.minimum(snow, WINTER_MM) * (1.0 - warm)
    clear = np.minimum(snow, np.maximum(average_of_points(point_snow, point_land=land, weight=weight), least))
    return np.where(act, keeps * snow + (1.0 - keeps) * clear, snow)


def ground_by_height(*, point_value, point_snow, point_height, point_land, weight, height):
    """Skin or soil temperature of cells from the bare points alone, each first moved to the cell's ``height``.

    ``point_value`` and ``weight`` (4, cells) are the source's temperature and the four-point weights; a cell without a
    bare point gets NaN. With ``kept``, the share of its snow a cell kept (new over old), its temperature becomes
    ``kept * averaged + (1 - kept) * this``: all of this where the snow is gone, unchanged where it stayed.
    """
    land = np.asarray(point_land, dtype=bool)
    bare = land & (np.where(land, point_snow, np.inf) < COVERED_MM)
    part = np.where(bare, np.maximum(weight, 1e-6), 0.0)     # a cell at the snowy point itself still has bare neighbours
    here = np.where(bare, point_value, 0.0) - LAPSE * (height - np.where(bare, point_height, 0.0))
    return np.where(bare.any(axis=0), (part * here).sum(axis=0) / np.maximum(part.sum(axis=0), 1e-6), np.nan)


def _ramp(value, between):
    low, high = between
    return np.clip((value - low) / (high - low), 0.0, 1.0)


# --- Names of 3.0.19, kept for programs that import them ---
HEIGHT_APART_M = (100.0, 300.0)

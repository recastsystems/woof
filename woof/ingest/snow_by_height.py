"""Snow of a coarse source placed by height between source points that disagree.

A global analysis holds a glacier or the last snow of a range in single points: ECMWF's open data of 7 July 2026 06Z has
442 mm of snow water at 7.5 E, 46.0 N (3009 m) and none at most points round it. The four-point average spreads such a
point over every cell between it and its neighbours, and a land model takes a cell as snow covered from 10 mm, so whole
valleys started under snow in July. Here those cells keep the average only as far as their height allows:

* no higher than the highest bare point of the four: no snow;
* at or above the lowest snowy point: the average, unchanged;
* in between: the share of the way up, linear in height.

The rule never adds snow. It leaves a cell alone where its four points agree (all snowy or all bare), where height does
not tell the snowy from the bare ones, where the ground at the bare points is cold, and on land ice.

The same average carried the snowy points' skin and soil temperature. A cell that loses its snow takes them from the
bare points instead (``ground_by_height``), in the measure in which it loses the snow: one that keeps a quarter of it
keeps a quarter of the averaged temperature. Both engines use these two functions and these numbers.
"""
from __future__ import annotations

import numpy as np

#: Snow water (mm) from which a point, like a cell, counts as snow covered: real.exe's SNOWC threshold.
COVERED_MM = 10.0
#: The lowest snowy point stands this much (m) above the highest bare one: below the first number the rule does not act,
#: from the second it acts in full, linear between.
HEIGHT_APART_M = (100.0, 300.0)
#: Top-layer soil temperature (C), the plain mean of the bare points: at or below the first number the rule does not act
#: (winter: snow lies at any height), from the second it acts in full, linear between.
BARE_GROUND_C = (5.0, 10.0)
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
    apart = np.where(differ, low_snowy - np.where(differ, top_bare, 0.0), 0.0)
    ground = np.where(bare, point_soil_c, 0.0).sum(axis=0) / np.maximum(bare.sum(axis=0), 1)
    act = _ramp(apart, HEIGHT_APART_M) * _ramp(ground, BARE_GROUND_C)
    share = np.clip((height - np.where(differ, top_bare, 0.0)) / np.where(apart > 0.0, apart, 1.0), 0.0, 1.0)
    return np.where(differ, snow * (1.0 - act * (1.0 - share)), snow)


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

"""Snow on a lake starts at the source's temperature, not at lakeini's 250 K."""
import numpy as np

from woof.core.lake import LAKE_SNOW_LAYERS, _layout_offsets, snow_from_the_start
from woof.core.lake_schema import LAKE_STATE_LAYOUT, LAKE_STATE_WORDS


def _columns():
    """A deep snow cover (five layers), a thin one (two) and open water, as lakeini leaves them."""
    at = _layout_offsets(LAKE_STATE_LAYOUT)
    columns = np.zeros((LAKE_STATE_WORDS, 3), np.float32)
    columns[at["snl2d"][0]] = (-5, -2, 0)
    snow, dz = at["t_soisno3d"][0], at["dz3d"][0]
    columns[snow:snow + 5, 0] = 250
    columns[snow + 3:snow + 5, 1] = 250
    columns[dz:dz + 5, 0] = (0.02, 0.05, 0.11, 0.23, 0.29)
    columns[dz + 3:dz + 5, 1] = (0.03, 0.03)
    columns[snow + 5:snow + 15] = 277
    columns[at["t_lake3d"][0]] = (272, 280, 281)
    return at, columns


def test_snow_on_a_lake_starts_between_the_skin_and_the_ice():
    """THE BREAKAGE THIS PREVENTS (24 Dec 2026): the lakes of southern Alaska lost 6 to 10 K in the first hour of a forecast."""
    at, columns = _columns()
    before = columns.copy()
    snow_from_the_start(columns, np.asarray([262, 275, 281], np.float32), np)
    first = at["t_soisno3d"][0]
    deep = columns[first:first + LAKE_SNOW_LAYERS, 0]
    assert np.all(np.diff(deep) > 0) and 262 < deep[0] < 262.3 and 269 < deep[-1] < 272
    np.testing.assert_allclose(columns[first + 3:first + 5, 1], 273.15, rtol=1e-6)      # thawing: never above freezing
    changed = np.zeros(columns.shape, bool)
    changed[first:first + 5, 0] = True
    changed[first + 3:first + 5, 1] = True
    np.testing.assert_array_equal(columns[~changed], before[~changed])                  # open water, soil, empty layers

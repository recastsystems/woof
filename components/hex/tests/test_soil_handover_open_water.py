"""Open water the RRFS export gives no soil for (the WPS -1e30) is handed over as missing, not refused.

The excerpt is real: the nine RUC soil nodes of the RRFS 2026-11-25 12Z f000 WPS intermediate that `woof hex
init-source --source rrfs-gfs` (an hrrrv5 zoom globe) wrote for its RRFS cut, 4 x 3 nodes at 0.025 degrees from
42.000 N 87.307 W (the Illinois shore of Lake Michigan): seven land columns and five Lake Michigan columns that are
-1e30 at every node of both fields (values rounded to 0.01 K and 0.001 m3 m-3 here). Before this was read, the whole cut (328,975 such water nodes) stopped the start
with "soil handover: nonpositive soil temperature or negative soil water", on every cycle.
"""
import numpy as np
import pytest

from woof.hex.soil_handover import RUC_DEPTHS_M, RUC_NAMES, node_bounds, prepare_soil_met, remap_column

import woof.hex.hrrr_intermediate as hi
from test_soil_handover import read_soil, write_met

M = -1.0000000150474662e+30
# [node][x][y]; the nodes are RUC's own nine depths (0, 1, 4, 10, 30, 60, 100, 160, 300 cm)
T_TOP = [[273.98, 273.98, 273.98], [273.64, 273.79, M], [273.64, M, M], [273.64, M, M]]
T = np.array([
    T_TOP,
    [[274.22, 274.22, 274.22], [273.89, 274.05, M], [273.89, M, M], [273.89, M, M]],
    [[274.91, 274.91, 274.91], [274.66, 274.84, M], [274.66, M, M], [274.66, M, M]],
    [[276.15, 276.15, 276.15], [276.07, 276.26, M], [276.07, M, M], [276.07, M, M]],
    [[279.31, 279.31, 279.31], [279.44, 279.74, M], [279.44, M, M], [279.44, M, M]],
    [[282.34, 282.34, 282.34], [282.34, 282.91, M], [282.34, M, M], [282.34, M, M]],
    [[284.64, 284.64, 284.64], [284.55, 285.35, M], [284.55, M, M], [284.55, M, M]],
    [[286.25, 286.25, 286.25], [286.29, 287.38, M], [286.29, M, M], [286.29, M, M]],
    [[289.90, 289.90, 289.90], [289.96, 289.93, M], [289.96, M, M], [289.96, M, M]],
], dtype=np.float32)
Q = np.array([
    [[.159, .159, .159], [.156, .161, M], [.156, M, M], [.156, M, M]],
    [[.160, .160, .160], [.156, .162, M], [.156, M, M], [.156, M, M]],
    [[.164, .164, .164], [.160, .165, M], [.160, M, M], [.160, M, M]],
    [[.170, .170, .170], [.166, .171, M], [.166, M, M], [.166, M, M]],
    [[.186, .186, .186], [.181, .187, M], [.181, M, M], [.181, M, M]],
    [[.201, .201, .201], [.195, .202, M], [.195, M, M], [.195, M, M]],
    [[.215, .215, .215], [.209, .216, M], [.209, M, M], [.209, M, M]],
    [[.229, .229, .229], [.222, .230, M], [.222, M, M], [.222, M, M]],
    [[.249, .249, .249], [.241, .249, M], [.241, M, M], [.241, M, M]],
], dtype=np.float32)
WATER = T[0] < -1e20


def with_mask(path, land):
    """The first guess of ``write_met`` with a land mask."""
    target = hi.LatLonTarget(south=38., west=-98., dlat=.025, dlon=.025, nx=land.shape[0], ny=land.shape[1])
    with path.open("ab") as out:
        out.write(hi.wps_record_bytes(hdate="2022-03-05_15:00:00", xfcst=0., map_source="NCEP HRRR Model",
                                      field_name="LANDSEA", units="1", description="soil handover fixture",
                                      level=200100., target=target, values=land.T.astype(np.float32)))


def test_the_real_excerpt_is_what_the_check_met():
    assert WATER.sum() == 5 and (~WATER).sum() == 7
    assert np.all(T[:, WATER] < -1e20) and np.all(Q[:, WATER] < -1e20)


def test_rrfs_open_water_is_handed_over_missing_on_the_native_nodes():
    ot, oq, receipt = remap_column(T, Q, RUC_DEPTHS_M, node_bounds(RUC_DEPTHS_M))
    assert receipt["path"] == "native-nodes" and receipt["missing_columns"] == 5
    assert ot.tobytes() == T.tobytes() and oq.tobytes() == Q.tobytes()


def test_land_columns_remap_as_they_would_alone_on_other_depths():
    # The same columns read as four layers' midpoints (the GFS-shaped road): water stays missing, land is remapped
    # exactly as the land columns alone remap.
    z = np.array([.05, .25, .70, 1.50])
    b = np.array([0., .10, .40, 1., 2.])
    t4, q4 = T[[0, 3, 5, 7]], Q[[0, 3, 5, 7]]
    ot, oq, receipt = remap_column(t4, q4, z, b)
    land_t, land_q, _ = remap_column(t4[:, ~WATER], q4[:, ~WATER], z, b)
    assert receipt["missing_columns"] == 5
    assert np.array_equal(ot[:, ~WATER], land_t) and np.array_equal(oq[:, ~WATER], land_q)
    assert np.all(ot[:, WATER] == -1.0e30) and np.all(oq[:, WATER] == -1.0e30)


def test_a_partly_missing_column_or_a_real_bad_value_is_still_refused():
    t = T.copy()
    t[4, 0, 0] = M                       # one node of a land column
    with pytest.raises(ValueError, match="partly missing"):
        remap_column(t, Q, RUC_DEPTHS_M, node_bounds(RUC_DEPTHS_M))
    q = Q.copy()
    q[:, 3, 2] = 0.2                     # water in a column whose temperature is missing
    with pytest.raises(ValueError, match="partly missing"):
        remap_column(T, q, RUC_DEPTHS_M, node_bounds(RUC_DEPTHS_M))
    t = T.copy()
    t[0, 0, 0] = 0.
    with pytest.raises(ValueError, match="nonpositive soil temperature"):
        remap_column(t, Q, RUC_DEPTHS_M, node_bounds(RUC_DEPTHS_M))


def test_water_with_a_soil_temperature_and_no_soil_water_is_open_water_and_land_is_refused(tmp_path):
    """RRFS gives nine such points of Whitefish Bay on 19 Dec 2026 06Z: 269.2 K at every node and no soil water."""
    t = T.copy()
    t[:, 3, 2] = 269.2
    for name, mask, stops in (("water", np.where(WATER, 0.0, 1.0), False), ("land", np.ones(WATER.shape), True),
                              ("none", None, True)):
        source = tmp_path / f"{name}.met"
        write_met(source, t, Q, legacy=False)
        if mask is not None:
            with_mask(source, mask)
        if stops:
            with pytest.raises(ValueError, match="partly missing"):
                prepare_soil_met(source, tmp_path / f"{name}.out")
            continue
        met, count, receipt = prepare_soil_met(source, tmp_path / f"{name}.out")
        assert count == 9 and receipt["missing_columns"] == 5 and receipt["water_columns_with_half_a_soil"] == 1
        ot, oq, _ = read_soil(met)
        assert np.array_equal(ot, T) and np.array_equal(oq, Q)


def test_the_met_with_open_water_reaches_the_worker(tmp_path):
    source = tmp_path / "rrfs.met"
    write_met(source, T, Q, legacy=False)
    met, count, receipt = prepare_soil_met(source, tmp_path / "normalized.met")
    assert count == 9 and receipt["missing_columns"] == 5
    ot, oq, _ = read_soil(met)
    assert np.array_equal(ot, T) and np.array_equal(oq, Q)
    assert np.isfinite(receipt.get("max_water_error_after_float32_m", 0.))

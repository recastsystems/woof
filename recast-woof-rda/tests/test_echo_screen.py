"""The weak-echo screen of build-obs (--echo-screen, experimental, off by default; WOOF-RDA 1.2.5)."""
import numpy as np
import pytest

from woof_rda.obs.echo_screen import screen_weak_echo

KM = 1.0 / 111.2  # degrees of latitude


def run(rows, **kw):
    a = np.array(rows, dtype=float)
    return screen_weak_echo(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], **kw)


def test_insect_layer_becomes_no_echo_and_the_storm_stays():
    storm = [(28.5, -80.6, 3000, 45, 0), (28.5, -80.6, 7000, 30, 0)]
    insects = [(28.5 + 40 * KM, -80.6 + 0.01 * i, 1200, 8, 0) for i in range(20)]
    dbz, clear, rec = run(storm + insects)
    assert list(dbz[:2]) == [45, 30] and not clear[:2].any()
    assert (dbz[2:] == 0).all() and clear[2:].all()
    assert rec["echo_gates"] == 22 and rec["turned_to_no_echo"] == 20


def test_weak_echo_beside_rain_is_kept_up_to_the_radius():
    dbz, clear, _ = run([(28.5, -80.6, 2000, 25, 0), (28.5 + 7.9 * KM, -80.6, 1000, 6, 0), (28.5 + 8.2 * KM, -80.6, 1000, 6, 0)])
    assert list(dbz) == [25, 6, 0] and list(clear) == [False, False, True]


def test_weak_echo_aloft_counts_as_a_growing_cell():
    dbz, clear, _ = run([(28.5, -80.6, 4500, 12, 0), (28.5, -80.6, 1500, 9, 0)])
    assert list(dbz) == [12, 9] and not clear.any()


def test_clear_air_reports_and_inputs_are_not_touched():
    z = np.array([0.0, 8.0]); ca = np.array([1, 0])
    out, clear, _ = screen_weak_echo(np.array([28.0, 29.0]), np.array([-81.0, -81.0]), np.array([1000.0, 1000.0]), z, ca)
    assert list(z) == [0.0, 8.0] and list(ca) == [1, 0] and list(out) == [0.0, 0.0] and clear.all()


def test_no_echo_and_no_rain_volumes():
    e = np.zeros(0)
    assert screen_weak_echo(e, e, e, e, e)[2]["echo_gates"] == 0
    assert run([(28.5, -80.6, 1000, 12, 0)])[1].all()


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError):
        screen_weak_echo(np.zeros(2), np.zeros(3), np.zeros(2), np.zeros(2), np.zeros(2))


def test_build_obs_leaves_the_gates_alone_unless_asked():
    from woof_rda.obs.build_cycle_obs import screened_window
    z = {"latitude": np.array([28.5, 28.9], np.float32), "longitude": np.array([-80.6, -80.6], np.float32),
         "height": np.array([3000.0, 1200.0], np.float32), "reflectivity": np.array([45.0, 8.0], np.float32),
         "isClearAir": np.zeros(2, np.int32), "error": np.ones(2, np.float32)}
    res = {"z": z}
    assert screened_window(res, False) == (res, None)
    out, rec = screened_window(res, True)
    assert out["z"]["reflectivity"].tolist() == [45.0, 0.0] and out["z"]["isClearAir"].tolist() == [0, 1]
    assert out["z"]["isClearAir"].dtype == np.int32 and out["z"]["reflectivity"].dtype == np.float32
    assert res["z"]["reflectivity"].tolist() == [45.0, 8.0] and rec["turned_to_no_echo"] == 1

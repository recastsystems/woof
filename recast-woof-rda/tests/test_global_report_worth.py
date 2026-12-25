"""How much one upper-air report is believed (unit 30 of the science check, 23 Dec 2026).

THE BREAKAGE THIS PREVENTS: a balloon whose sensor is broken (45 K too cold) keeps a pull of 3 errors at each level; one
balloon's 110 temperatures, four a model layer with the same misfit, each count as a report of their own; and a station
in a valley is compared with a pressure 1 hPa too high."""
import numpy as np

from woof_rda.engines.global_4dvar import global_obs_ops as G

G0, RD = G.GRAVITY, G.R_D


def _state(slope_m=0.0, lapse=0.0065, nz=30):
    lat = np.array([40.0, 40.5, 39.75, 39.75])
    lon = np.array([100.0, 100.0, 100.6, 99.4])
    zs = 800.0 + slope_m * np.array([0.0, 1.0, -1.0, 0.0])
    z = zs[None] + np.linspace(20.0, 15000.0, nz)[:, None]
    t = 290.0 - lapse * z
    p = 101325.0 * (t / 290.0) ** (G0 / RD / lapse)
    ps = 101325.0 * ((290.0 - lapse * zs) / 290.0) ** (G0 / RD / lapse)
    return G.latlon_to_unit_xyz(lat, lon), dict(u=0 * p, v=0 * p, T=t, qv=0 * p, p=p, p_sfc=ps, z_mid=z, z_sfc=zs)


def _balloon(phys, values, p_pa, ids):
    n = len(values)
    return G.UpperAirObsSet("global_raob", np.full(n, 40.1), np.full(n, 100.1), np.asarray(p_pa, float), np.full(n, "T"),
                            np.asarray(values, float), np.full(n, 1.2), report_id=None if ids is None else np.asarray(ids))


def test_a_broken_thermometer_leaves_the_cost_and_a_warm_valley_stays():
    xyz, phys = _state()
    p = np.array([80000.0, 80000.0, 80000.0])
    plain = G.GlobalObsOperator(xyz, phys, G.GlobalObsSlot(0, raob=_balloon(phys, np.zeros(3), p, None)), gross_temp_k=0.0)
    model = plain.ops["global_raob"].forward(phys)
    op = G.GlobalObsOperator(xyz, phys, G.GlobalObsSlot(0, raob=_balloon(phys, model + [-45.0, 15.0, 0.5], p, None)))
    assert op.ops["global_raob"].qc_mask.tolist() == [0.0, 1.0, 1.0]
    off = G.GlobalObsOperator(xyz, phys, G.GlobalObsSlot(0, raob=_balloon(phys, model + [-45.0, 15.0, 0.5], p, None)), gross_temp_k=0.0)
    assert off.ops["global_raob"].qc_mask.tolist() == [1.0] * 3


def test_the_values_of_one_balloon_in_one_layer_weigh_as_one_report():
    xyz, phys = _state()
    at = float(np.exp(np.log(phys["p"][10]).mean()))
    model = G.GlobalObsOperator(xyz, phys, G.GlobalObsSlot(0, raob=_balloon(phys, [0.0], [at], None)), gross_temp_k=0.0).ops["global_raob"].forward(phys)[0]
    cost = lambda n, ids: G.GlobalObsOperator(xyz, phys, G.GlobalObsSlot(0, raob=_balloon(phys, np.full(n, model + 1.0), np.full(n, at), ids))).eval_cost_and_cotangent(phys)[0]
    one = cost(1, [7])
    assert abs(cost(4, [7] * 4) / one - 1.0) < 1e-12           # four copies from one balloon: one report
    assert abs(cost(4, [7, 7, 8, 8]) / one - 2.0) < 1e-12      # two balloons: two
    assert abs(cost(4, None) / one - 4.0) < 1e-12              # no numbers given: as before


def test_pressure_at_a_station_in_the_hills():
    for slope in (0.0, 300.0):
        xyz, phys = _state(slope)
        for off in (-1000.0, -500.0, 0.0, 500.0, 1000.0):
            z = np.array([800.0 + off])
            obs = G.SurfaceObsSet(np.array([40.12]), np.array([100.12]), z, np.array(["p_sfc"]), np.zeros(1), np.ones(1), gross_check_sigma=0.0)
            got = G.GlobalObsOperator(xyz, phys, G.GlobalObsSlot(0, sfc=obs)).ops["global_sfc"].forward(phys)[0]
            truth = 101325.0 * ((290.0 - 0.0065 * z[0]) / 290.0) ** (G0 / RD / 0.0065)
            assert abs(got - truth) < 15.0, (slope, off, got - truth)      # was up to 160 Pa


def test_an_occultation_far_from_the_background_is_left_out():
    xyz, phys = _state()
    z = np.array([5000.0, 9000.0, 9000.0])
    make = lambda v: G.GlobalObsOperator(xyz, phys, G.GlobalObsSlot(0, gpsro=G.GpsroObsSet(np.full(3, 40.1), np.full(3, 100.1), z, v, np.ones(3))))
    n = make(np.ones(3)).ops["global_gpsro"].forward_with_partials(phys)[0]
    assert make(n * [1.02, 1.05, 1.2]).ops["global_gpsro"].qc_mask.tolist() == [1.0, 1.0, 0.0]

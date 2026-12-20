"""Storm motion between two archived parent frames, before ring reduction."""
import argparse
from types import SimpleNamespace

import numpy as np
import pytest


def test_downscale_opt_in_and_default(tmp_path):
    from woof.downscale import register_cli
    p = argparse.ArgumentParser()
    sp = p.add_subparsers()
    register_cli(sp)
    door = sp.choices["downscale"]
    opts = [a for a in door._actions if "--child-transport" in a.option_strings]
    assert len(opts) == 1
    assert tuple(opts[0].choices) == ("linear", "steering", "auto")
    assert "experimental" in opts[0].help.lower()
    assert door.get_default("child_transport") == "linear"

    from woof.offline_edge import child_transport
    path = tmp_path / "child.toml"
    path.write_text("[run]\n")
    args = ["downscale", "archive", "--out", "run"]
    assert child_transport(p.parse_args(args), path) == "linear"
    path.write_text('[run]\nlbc_child_transport="auto"\n')
    assert child_transport(p.parse_args(args), path) == "auto"
    for choice in opts[0].choices:
        flags = args + ["--child-transport", choice]
        assert child_transport(p.parse_args(flags), path) == choice


def test_dispatch_clock_and_explicit_zero(capsys):
    from woof.offline_edge import edge_plan, plan_child_edge
    cfg = SimpleNamespace(dt=4/3, moist=True, lbc_hydrometeor_envelope_km=0.,
                          dx=320., dy=320., mp_physics=18, eta_levels=None)
    assert edge_plan(cfg, 900).policy == "linear"
    plan, summary = plan_child_edge(cfg, 900, "auto", source_mp=18, announce=True)
    assert plan.seconds == summary["interval_seconds"] == 60
    assert plan.policy == summary["child_transport"] == "auto"
    assert "experimental" in capsys.readouterr().err
    assert edge_plan(cfg, 60, "auto", source_mp=18).policy == "linear"
    assert edge_plan(cfg, 900, "steering").policy == "steering"
    cfg.dt = 5
    assert edge_plan(cfg, 305, "auto", source_mp=18).seconds == 5
    with pytest.raises(ValueError, match="same microphysics"):
        edge_plan(cfg, 900, "auto", source_mp=8)
    cfg.lbc_hydrometeor_envelope_km = 5
    with pytest.raises(ValueError, match="hold"):
        edge_plan(cfg, 900, "auto", source_mp=18)


def test_normal_and_tangential_half_maximum_width():
    from woof.offline_transport import displacement_ratio
    # At one width in either direction keep the linear table. Both at
    # once cross the elliptical threshold. Separate cores stay separate.
    rain = np.zeros((1, 16, 22), "f")
    rain[0, 3:7, 2:10] = 1
    rain[0, 3:7, 12:14] = 1
    def chi(u, v):
        flow = np.broadcast_to(np.array([u, v], "f")[:, None, None], (2, 16, 22))
        return displacement_ratio(rain, flow, np)
    assert chi(8, 0)[4, 4] == 1
    assert chi(0, 4)[5, 5] == 1
    assert chi(8, 4)[4, 4] == pytest.approx(2**0.5)
    assert chi(8, 0)[4, 12] == 4
    assert not np.any(chi(0, 0))


def test_full_field_crossing_linear_time_weights_and_moments():
    from woof.offline_transport import reconstruct
    # The child west edge x=8 is dry at both endpoints. Its t=1/4 donor
    # lies two cells OUTSIDE the child. Endpoints differ in amplitude.
    a = np.zeros((3, 2, 20, 20), "f")
    a[:, 1, 7, 6] = [2, 10, .04]
    b = 3*np.roll(a, 8, axis=-1)
    x, y = np.array([8., 8.], "f"), np.array([7., 10.], "f")
    flow = np.zeros((2, 20, 20), "f")
    flow[0] = 8
    rows = list(reconstruct(a, b, x, y, flow, np.ones_like(flow[0])*8,
                            np.ones_like(flow[0]), 4, np))
    values, active, supported = rows[0]
    assert active.all() and supported.all()
    np.testing.assert_allclose(values[:, 1, 0], [3., 15., .06])
    assert not np.any(values[:, :, 1])
    assert not np.any(rows[1][0])
    assert not np.any(rows[2][0])


def test_no_clamped_trajectories_and_linear_at_threshold():
    from woof.offline_transport import reconstruct
    q = np.zeros((1, 1, 10, 10), "f")
    q[0, 0, 3, 0] = 100
    flow = np.zeros((2, 10, 10), "f")
    flow[0] = 6
    x, y = np.array([1.], "f"), np.array([3.], "f")
    chi = np.ones_like(flow[0])
    for ratio in (1., 2.):
        (v, active, supported), = reconstruct(q, q, x, y, flow, chi*ratio, chi, 2, np)
        assert not supported.item()
        assert not v.any()
        assert active.item() == (ratio > 1)


def test_midpoint_trajectory_in_spatially_changing_wind():
    from woof.offline_transport import trace
    y, x = np.indices((20, 20), dtype="f")
    flow = np.stack((x, 0*y))
    (px, py, ok), = trace(flow, np.array([4.]), np.array([4.]), .25, 1, np)
    # Midpoint wind 4.5, not the initial 4.
    assert px.item() == 5.125 and py.item() == 4 and ok.item()


def test_compact_fallback_respects_inflow_and_interior():
    from woof.offline_transport import _fallback
    a, b = np.full(2, 2.), np.full(2, 6.)
    # tau=dt/4. The midpoint has no inflow endpoint support. The outflow
    # follows the extrapolated interior including at the midpoint.
    args = (a, b, 2*a, 2*b)
    flags = (4., np.array([True, False]), np)
    np.testing.assert_allclose(_fallback(*args, .5, *flags), [0., 8.])
    np.testing.assert_allclose(_fallback(*args, 0., *flags), [2., 4.])
    np.testing.assert_allclose(_fallback(*args, 1., *flags), [6., 12.])


def test_transport_config_is_child_only(tmp_path):
    from woof.config import load_config
    path = tmp_path/"case.toml"
    path.write_text('[run]\nlbc_child_transport="drift"\n')
    with pytest.raises(ValueError, match="lbc_child_transport must"):
        load_config(path, child_static=True)
    path.write_text('[run]\nlbc_child_transport="auto"\n')
    with pytest.raises(ValueError, match="unknown key"):
        load_config(path)


def test_short_run_retains_future_forcing_but_counts_only_served_span(monkeypatch):
    from woof import offline_transport as tr
    cfg = SimpleNamespace(dt=1, dx=320., dy=320., moist=True, mp_physics=18,
                          lbc_hydrometeor_envelope_km=0., run_seconds=30., eta_levels=None)
    p = tr.oc.OfflineChildPlacement(24, 24, 24, 24, 3, 8, 8)
    from woof.offline_edge import edge_plan
    plan = edge_plan(cfg, 120, "auto", source_mp=18)
    contract = SimpleNamespace(frames=(0, 1, 2), interval_seconds=120)

    def interpolate(frame):
        return SimpleNamespace(fields={"qr": np.ones((1, 24, 24), "f")}, receipt=frame)

    def donor(frame, names, cfg, x, y, axis, sign, xp):
        q = np.full((1, 1, 24, 24), (2, 2, 8)[frame], "f")
        return tr.Donor(q, None, None, np.ones((1, x.size), "f"))

    def motion(*args):
        ones = np.ones((24, 24), "f")
        return np.zeros((2, 24, 24), "f"), 2*ones, ones

    monkeypatch.setattr(tr, "_donor", donor)
    monkeypatch.setattr(tr, "_motion", motion)
    result = tr.prepare(contract, p, cfg, plan, interpolate, "cpu", 5, 1, 4)
    # Forcing 1 -> 2 over the first minute. Stop halfway through it.
    assert result.edge_receipt["served_fraction_of_source"]["qr"] == pytest.approx(1.25)
    assert len(result.boundaries.intervals) == 4
    assert result.frame_receipts == (0, 1, 2)
    late = result.boundaries.interval_at(190)
    np.testing.assert_array_equal(late.fields["qr"].west.value, 5.)

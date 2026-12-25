"""The lowest air of a moved region belongs to the ground under it.

THE BREAKAGE THIS PREVENTS (storm-following 3 km run of 22 Dec 2026): a move read temperature at its height above the sea.
Over uneven ground with a cold surface layer an old cell with lower ground gave the air from above that layer, and one with
higher ground gave nothing colder for it, so every move left snow-covered land 0.5 K too warm at 2 m for hours.
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from woof.hex.moving_remap import ConservativeMap
from woof.hex.moving_vertical import NEAR_GROUND_M, HeightConservativeMap, height_remap_options

LEVELS = np.array([0., 18., 38., 62., 86., 118., 148., 188., 238., 320., 430., 600., 900., 1500., 2600., 4500., 8000., 14000., 20000.])
TOP = LEVELS[-1]
N = 400


def column(ground):
    return ground + LEVELS[:, None]*(1 - ground/TOP)


def night(z, ground, cold=8.):
    """Potential temperature: 4 K/km in the free air and a surface layer ``cold`` K colder, 60 m deep, on any ground."""
    centre = .5*(z[1:] + z[:-1])
    return 280. + .004*centre - cold*np.exp(-(centre - ground)/60.)


def region(rough, backend='cpu', **options):
    """Old and new cells of one size, each new cell over three old ones, on ground that differs by ``rough`` metres."""
    rng = np.random.default_rng(22122026)
    old, new = 600. + rough*rng.uniform(-1, 1, N), 600. + rough*rng.uniform(-1, 1, N)
    share = .25*np.eye(N) + .5*np.roll(np.eye(N), 1, axis=1) + .25*np.roll(np.eye(N), 2, axis=1)
    source, target, nominal = column(old), column(new), np.diff(LEVELS)
    horizontal = ConservativeMap(csr_matrix(share), np.ones(N), np.ones(N), {})
    options = options or height_remap_options()
    w = HeightConservativeMap(horizontal, source, target, nominal, nominal, backend=backend, **options)
    theta = night(source, old)
    exner = 1. - 9.81*.5*(source[1:] + source[:-1])/(1004.5*290.)
    rho = 1e5/287.*exner**2.5/theta*np.diff(source, axis=0)/nominal[:, None]
    w.follow_temperature(rho*theta)
    w.extend_below_ground(theta, exner)
    return w, rho, theta, night(target, new), old, new


def carried(w, rho, value):
    return w.mass_intensive(rho*value, density=rho)/w.mass_intensive(rho, density=rho)


@pytest.mark.parametrize('rough,bound', [(0., 1e-6), (50., .06), (200., .20)])
def test_a_cold_night_over_hills_is_as_cold_after_a_move(rough, bound):
    w, rho, theta, truth, _, _ = region(rough)
    error = carried(w, rho, theta) - truth
    # The lowest layers, up to 60 m: the bias of the whole region. The height map alone left +1.25 and +2.7 K in the lowest.
    assert np.abs(error[:3].mean(axis=1)).max() <= bound
    free = LEVELS[:-1] >= 600.
    assert np.abs(error[free]).max() < .6


def test_pressure_is_the_height_map_s_and_the_density_follows_the_temperature(monkeypatch):
    import woof.hex.moving_vertical as mv
    w, rho, theta, _, _, _ = region(200.)
    mass, heat = w.mass_intensive(rho, density=rho), w.mass_intensive(rho*theta, density=rho)
    monkeypatch.setattr(mv, 'NEAR_GROUND_M', 1e-9)
    before = region(200.)[0]
    assert len(before.near_ground()) == 0
    np.testing.assert_allclose(heat, before.mass_intensive(rho*theta, density=rho), rtol=1e-12)
    n, own = len(w.near_ground()), before.mass_intensive(rho, density=rho)
    assert 0 < n < 9 and np.all(w.near_ground()[0] > .9)
    np.testing.assert_allclose(mass[n:], own[n:], rtol=1e-4)
    assert (mass/own - 1)[0].mean() > .005           # colder air at one pressure is denser


def test_the_column_balance_keeps_the_cold():
    """THE BREAKAGE THIS PREVENTS (22 Dec 2026): colder air on the height map's own mass had too low a pressure for the
    column above it, and the balance after the map warmed it again, to the kelvin."""
    from woof.hex.moving_balance import remap_balanced_thermodynamics
    w, _, theta, truth, old, new = region(200.)
    nominal = np.diff(LEVELS)
    middle = .5*(nominal[1:] + nominal[:-1])
    rdzu, fzm, fzp = np.ones(N_LAYERS := len(nominal)), np.full(N_LAYERS, .5), np.full(N_LAYERS, .5)
    rdzu[1:], fzm[1:], fzp[1:] = 1/middle, .5*nominal[:-1]/middle, .5*nominal[1:]/middle
    vertical = lambda ground: SimpleNamespace(dzw=nominal, rdzu=rdzu, fzm=fzm, fzp=fzp,
                                              zz=nominal[:, None]/np.diff(column(ground), axis=0))
    v, zz = vertical(old), vertical(old).zz
    p = np.empty_like(theta); p[-1] = 5000.
    rho = lambda k: 1e5*(p[k]/1e5)**(1/1.4)/(287.*zz[k])/theta[k]
    for k in range(N_LAYERS - 1, 0, -1):             # a column at rest by the model's own vertical force
        p[k-1] = p[k]
        for _ in range(60):
            p[k-1] = p[k] + 9.80616/rdzu[k]*(fzm[k]*rho(k) + fzp[k]*rho(k-1))
    r = np.stack([rho(k) for k in range(N_LAYERS)])
    nothing = lambda a: SimpleNamespace(rho_base=0*a, rho_theta_base=0*a, exner_base=0*a)
    payload = dict(vertical=v, scalar_names=[], state=dict(rho=r, rho_theta=r*theta, exner=(p/1e5)**(2/7),
        scalars=np.zeros((0, *r.shape)), density_perturbation=r, pressure_perturbation=p))
    mass, heat, *_ = remap_balanced_thermodynamics(payload, w, SimpleNamespace(vertical=vertical(new), reference=nothing(r)))
    error = np.asarray(heat, dtype=np.float64)/mass - truth
    assert np.abs(error[:3].mean(axis=1)).max() <= .25


def test_the_wind_and_the_rates_of_the_lowest_layer_stay_there():
    w, rho, _, _, old, new = region(200.)
    height = .5*(w.source_zgrid[1:] + w.source_zgrid[:-1]) - old
    speed = 3. + 9.*(1 - np.exp(-height/80.))       # 3 m/s at the ground, 12 above the surface layer
    agl = .5*(w.target_zgrid[1:] + w.target_zgrid[:-1]) - new
    truth = 3. + 9.*(1 - np.exp(-agl/80.))
    for moved in (carried(w, rho, speed), w.layer_intensive(speed)):
        assert np.abs((moved - truth)[0]).max() < .4
        assert abs((moved - truth)[:3].mean()) < .1


def test_totals_and_an_unmoved_column_are_kept():
    w, rho, theta, _, _, _ = region(200.)
    heat = w.mass_intensive(rho*theta, density=rho)
    assert abs(w.totals(heat, source=False)[0]/w.totals(rho*theta, source=True)[0] - 1) < 1e-13
    z = column(np.linspace(0., 900., N)); nominal = np.diff(LEVELS)
    same = HeightConservativeMap(ConservativeMap(csr_matrix(np.eye(N)), np.ones(N), np.ones(N), {}), z, z, nominal, nominal,
                                 backend='cpu', **height_remap_options())
    np.testing.assert_allclose(same.mass_intensive(rho*theta, density=rho), rho*theta, rtol=1e-12)


def test_a_terrain_aligned_map_and_other_levels_are_left_alone():
    assert len(region(200., **height_remap_options('terrain'))[0].near_ground()) == 0
    z, nominal = column(np.zeros(N)), np.diff(LEVELS)
    other = HeightConservativeMap(ConservativeMap(csr_matrix(np.eye(N)), np.ones(N), np.ones(N), {}), z, z[::2], nominal,
                                  np.diff(LEVELS[::2]), backend='cpu', **height_remap_options())
    assert len(other.near_ground()) == 0 and NEAR_GROUND_M > 0


@pytest.mark.skipif(os.environ.get('HEX_TEST_CUDA') != '1', reason='requires an owned CUDA card')
def test_the_card_gives_the_processor_s_words():
    pytest.importorskip('cupy')
    from woof.hex import numerics
    before = numerics.mode()
    numerics.set_mode('strict', source='test_moving_near_ground')
    try:
        host, rho, theta, _, _, _ = region(200.)
        card = region(200., backend='cuda')[0]
        for value in (rho, rho*theta, rho*(theta - 290.)):
            assert card.mass_intensive(value, density=rho).tobytes() == host.mass_intensive(value, density=rho).tobytes()
        rates = np.stack([theta, theta - 280.], axis=1)
        assert card.layer_intensive(rates).tobytes() == host.layer_intensive(rates).tobytes()
    finally:
        numerics.set_mode(before, source='test_moving_near_ground')

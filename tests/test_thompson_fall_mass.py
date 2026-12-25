"""The closed Thompson's ground gets the water its layers lose (kernels/thompson_fall.cu), mp_physics 8, 28 and 28 as WRF 3.9.

THE BREAKAGE THIS PREVENTS (3.0.20): every fall used the density of the newest temperature and vapour, while the model's
layers keep their dry air.  The built columns lost 0.05 (mp 8, 28) and 0.16 per cent (WRF 3.9) of their rain in one 18 s
step, and 0.35 and 0.59 per cent in one of 60 s."""
import numpy as np
import pytest

from test_thompson_real_column_host_parity import _run_tool


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return _run_tool(tmp_path_factory.mktemp("fall_mass"), "fall_mass_check.py")


@pytest.mark.parametrize("form", ["mp8", "mp28", "fork"])
@pytest.mark.parametrize("dt", [18, 60])
def test_the_ground_gets_what_the_layers_lose(result, form, dt):
    row = result[f"{form} {dt} s"]
    assert row["rain_mm"] > 0.1, row
    assert abs(row["left"]) < 1e-6 and row["worst"] < 2e-5, row
    assert row["wrf_fall"] < (-5e-4 if dt == 18 else -3e-3), row          # the fault, still there without the two launches


def test_the_adjoint_of_the_two_launches_is_their_transpose(monkeypatch):
    """<y, J x> = <J* y, x>, and J x is the difference quotient of the kernels' own statements."""
    pytest.importorskip("cupy")
    from woof.ad.regional.families.thompson_mp import handlers as H
    monkeypatch.setattr(H, "cp", np)
    rng, shape, wide = np.random.default_rng(3), (6, 2, 5), H.W.dtype
    t, p, qv = rng.uniform(220, 300, shape), rng.uniform(2e4, 1e5, shape), rng.uniform(1e-6, 2e-2, shape)
    qv[0, 0, 0] = -1e-6
    own, rain = p / (287.0 * t), rng.uniform(0.3, 1.2, shape) * rng.choice([-1.0, 0.0, 1.0], shape)

    def layer(t, p, qv):
        return (p / (287.0 * t * (1.0 + qv * (461.6 / 287.0))),)

    def fall(t, qv, own, frozen, rain):
        return (own * 287.04 * t * (np.maximum(1e-10, qv) + 0.622) / 0.622, own, np.where(rain != 0, np.sign(rain) * own, rain))

    for name, call, args, outs in (("thompson_layer_air", layer, (t, p, qv, np.zeros(shape)), (3,)),
                                   ("thompson_fall_air", fall, (t, qv, own, np.zeros(shape), rain), (2, 3, 4))):
        given = [i for i in range(len(args)) if not (name == "thompson_layer_air" and i == 3)]
        x = {i: rng.standard_normal(shape) * (np.abs(args[i]).mean() + 1e-3) for i in given}
        if name == "thompson_fall_air":
            x[4] = x[4] * (rain == 0)
        y = {i: rng.standard_normal(shape) for i in outs}
        jx = H.JVP_HANDLERS[name](None, args, x)
        grads = {i: np.zeros(shape, wide) for i in given}
        H.HANDLERS[name](None, args, y, grads)
        left, right = sum((y[i] * jx[i]).sum() for i in outs), sum((grads[i] * x[i]).sum() for i in given)
        assert left == pytest.approx(right, rel=1e-5)
        step = 1e-6
        plus, minus = (call(*(np.asarray(args[i], np.float64) + s * step * x.get(i, 0.0) for i in range(len(args))
                              if name == "thompson_fall_air" or i < 3)) for s in (1, -1))
        for i, a, b in zip(outs, plus, minus):
            quotient = (a - b) / (2 * step)
            keep = (rain != 0) if name == "thompson_fall_air" and i == 4 else np.ones(shape, bool)
            if name == "thompson_fall_air":
                keep = keep & (qv > 1e-5)
            np.testing.assert_allclose(jx[i][keep], quotient[keep], rtol=2e-4, atol=2e-4 * np.abs(quotient).max())

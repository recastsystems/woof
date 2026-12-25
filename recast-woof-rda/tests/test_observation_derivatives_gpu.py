"""Directional checks of the actual single precision observation costs."""
from types import SimpleNamespace as NS
import json
import os
import unittest

import numpy as np


class ObservationGradients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
            ready = cp.cuda.runtime.getDeviceCount() > 0
        except (ImportError, RuntimeError):
            ready = False
        if not ready:
            raise unittest.SkipTest("needs CUDA")
        cls.n = int(os.environ.get("WOOF_RDA_TEST_COLUMNS", "4"))
        print(cp.cuda.runtime.getDeviceProperties(0)["name"], cp.__version__, cls.n, 59)

    def check(self, name, cost, h, tol=.005, flat=False):
        j, ad = cost(0.)
        jp = cost(h)[0]
        jm = cost(-h)[0]
        from woof_rda.engines.fdcheck import direction
        row = direction(ad, jp, jm, h)                 # jp == jm judges nothing, so it cannot pass
        print(json.dumps(dict(name=name, cost=j, ad=ad, fd=row["fd"], plus=jp, minus=jm, judged=row["judged"],
                              flat=flat, step=h, relative=row["relative"], columns=self.n, tol=tol)), flush=True)
        self.assertGreater(j, 0.)
        if flat:
            # below a floor the cost is constant by construction: it must not move and the adjoint must be exactly 0
            # (a stated property, not a difference check)
            self.assertEqual((jp, jm), (j, j))
            self.assertEqual(ad, 0.)
            return
        self.assertTrue(row["judged"], "the centred difference is exactly 0: not judged")
        self.assertLess(row["relative"], tol)

    def test_dim_level(self):
        # The clipped exponential is constant, but its weight still multiplies Z.
        # Below the cutoff the correct derivative has the sign of the innovation.
        import cupy as cp
        from woof_rda.engines.fast.tempo_refl_gpu import tempo_refl_fwd_adj_s
        from woof_rda.engines.fast.multi_radar_obs_gpu import eval_mrms_3d_grid_and_cloud_rh

        a = cp.ones((self.n, 59), "f")
        obs = NS(valid_mask=a, z_obs_3d=a, comp_obs_2d=np.zeros(self.n, "f"))
        sr = a * .01
        sr[:, 0] = .06
        args = (sr, a * .00001, a * .00001)
        bg = (a, a * 290, a * 8e6, a * 4e6, a * 400)
        z, dr, _, _ = tempo_refl_fwd_adj_s(*args, *bg, a)
        self.assertTrue(bool(((z[:, 0] - z[:, 1]) * 4.5 > 30.).all()))
        self.assertTrue(bool((dr[:, 1] > 0).all()))
        g = cp.zeros_like(a)
        loss, _ = eval_mrms_3d_grid_and_cloud_rh(
            obs, *args, a, a, *bg[:2], a, *bg[2:], a, g, cp.zeros_like(a),
            cp.zeros_like(a), None, w_mrms_z=0, w_cloud_rh=0)
        print("composite", loss, float(z[0, 0]), float(z[0, 1]), float(g[0, 1]))
        self.assertTrue(bool((g[:, 1:] > 0).all()))
        # All layers have the same Huber multiplier. With this innovation
        # (delta=4, sigma=1.2, weight=4*2.5) the loss is on its linear limb.
        self.assertGreater(float(z[0, 0]), 4.8)
        expected = dr[:, 1] * (4 * 10 / 1.2 * np.exp(-30.))
        cp.testing.assert_allclose(g[:, 1], expected, rtol=2e-6, atol=0)

    def surface_probe(self, name, ix, step):
        import cupy as cp
        from woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad import PblSfclayF32Adjoint

        pbl = PblSfclayF32Adjoint(59, self.n, self.n + 1, 25.)
        a = cp.ones(self.n, "f")
        args = [a * v for v in (8., 2., 298., .005, 1., 95000., .985, 150.,
                                295., .3, .5, 0., .1)]
        start = float(args[ix][0])
        zero = cp.zeros_like(a)

        def evaluate(h):
            args[ix].fill(start + h)
            _, q, _, _ = pbl.diagnose_2m10m(*args)
            g = pbl.diagnose_2m10m_adjoint(*args, zero, a, zero, zero)
            return float(q.sum(dtype="d")), float(g.get(name, zero).sum(dtype="d"))

        self.check("surface_" + name, evaluate, step, tol=.003)

    def test_surface_pressure(self):
        self.surface_probe("p0", 5, 40.)

    def test_surface_density(self):
        self.surface_probe("rho0", 4, .05)

    def test_cloud_gate(self):
        import cupy as cp
        from woof_rda.engines.fast.multi_radar_obs_gpu import eval_mrms_3d_grid_and_cloud_rh

        one = cp.ones((self.n, 59), dtype="f")
        z = one * 40
        z[:, 30:] = 30
        height = one * 3000
        height[:, 30:] = 6000
        mrms = NS(comp_obs_2d=np.full(self.n, 40, "f"), valid_mask=one, clear_mask=one * 0, z_obs_3d=z)

        def evaluate(dq):
            aq = cp.zeros_like(one)
            _, j = eval_mrms_3d_grid_and_cloud_rh(
                mrms, one, one, one, one * (.004 + dq), one * .01, one, one, height,
                one, one, one, one, None, None, None, aq, w_mrms_z=0, w_mrms_comp=0)
            return j, float(aq.sum(dtype="d"))
        self.check("cloud_gate", evaluate, 1.e-4)

    def test_below_s_floor(self):
        import cupy as cp
        from woof_rda.engines.fast.tempo_refl_gpu import tempo_refl_fwd_adj_s

        one = cp.ones((self.n, 59), dtype="f")
        z, *grads = tempo_refl_fwd_adj_s(
            -one, -one, -one, one, one * 260, one * 8e6, one * 4e6, one * 400, one)
        self.assertTrue(bool(cp.isfinite(z).all()))
        for g in grads:
            self.assertEqual(float(cp.max(abs(g))), 0.)

    def probe(self, term, key, h, *, q=.0002, rt=264., qg=.0001, tol=.005, flat=False):
        import cupy as cp
        from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D
        from woof_rda.engines.fourdvar.obs_and_b_gpu import eval_prog_state_obs_and_cotangent
        from woof_rda.engines.fourdvar.all7_obs_operators_gpu import eval_all7_extra_obs_and_cotangent

        n, nz = self.n, 59
        ci = cp.arange(n, dtype="i")
        one = cp.ones(n, dtype="f")
        # Wind reconstruction is unused by the scalar costs here.
        model = NS(n_cells=n, n_edges=n, nz=nz, n_edges_pad=n+1, zz_d=cp.ones((nz, n), "f"),
                   fzm_d=cp.full(nz+1, .35, "f"), fzp_d=cp.full(nz+1, .65, "f"),
                   w0_e_d=one, w1_e_d=one*0, coe_c0_d=ci, coe_c1_d=ci,
                   edge_to_cell_uv=lambda x: (x[:, :n], x[:, :n]))
        if term == "abi_wv":        # a channel needs a column that cools with height
            model.zz_d = cp.asarray(np.repeat(np.linspace(1.2, .3, nz, dtype="f")[:, None], n, 1))
        mixed = cp.zeros((nz, n), "f")
        mixed[16:30] = 1 / 14
        state = {k: cp.full((nz, n+1), v, "f") for k, v in (("rho", 1.), ("rho_theta", rt), ("rho_u", 0.))}
        state["rho_w"] = cp.full((nz+1, n+1), .6, "f")
        sc = state["scalars"] = cp.zeros((6, nz, n+1), "f")
        sc[0], sc[4], sc[5] = q, .001, qg
        target = sc[key] if isinstance(key, int) else state[key]
        start = float(target[0, 0])
        slot = NS(path=cp.full((nz, n), 250., "f"), level_w=mixed, cell_idx=ci, lev_idx=ci*0+21, n_obs=n, fed=one*8, weight=one,
                  rh_target=one*.95, inv_sigma=one, bias_c08=0., bias_c09=0., bias_c10=0.,
                  tb_c08=one*220, tb_c09=one*220, tb_c10=one*220,
                  is_clear_air=ci < 0, z_obs=one*10,
                  interp=GpuObsInterp3D(n, nz, ci, ci, ci, one, one*0, one*0, ci*0+21, ci*0+22,
                                        one*.75, one*.25))
        args = dict(z_slot=None, rh_slot=None, vr_slot=None, asos_slot=None,
                    n0r_cnz=None, n0g_cnz=None, rhog_cnz=None)
        if term == "z_slot":
            a = cp.ones((n, nz), "f")
            args.update(n0r_cnz=a*8e6, n0g_cnz=a*4e6, rhog_cnz=a*400)

        def evaluate(step):
            target[:] = start + step
            if term in ("abi_wv", "glm_slot"):
                g = {k: cp.zeros_like(v) for k, v in state.items()}
                costs = eval_all7_extra_obs_and_cotangent(model, state, g, **{term: slot})
            else:
                args[term] = slot
                costs, g = eval_prog_state_obs_and_cotangent(model, state, **args)
            grad = g["scalars"][key] if isinstance(key, int) else g[key]
            return sum(costs.values()), float(grad.sum(dtype="d"))

        self.check(f"{term}/{key}/q{q}/rt{rt}", evaluate, h, tol, flat)

    def test_clear_air_cost_has_no_step(self):
        """A no-echo report leaves cloud under 5 dBZ, which no radar sees; above, the cost grows by what its slope says, and no more."""
        import cupy as cp
        from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D
        from woof_rda.engines.fourdvar.obs_and_b_gpu import NO_ECHO_FROM, eval_prog_state_obs_and_cotangent

        self.assertAlmostEqual(10. * np.log10(10. ** (.1 * float(NO_ECHO_FROM)) - 1.), 5., places=4)      # its scale is 10 log10(Z + 1)
        n, nz = 400, 59
        ci = cp.arange(n, dtype="i")
        one = cp.ones(n, dtype="f")
        model = NS(n_cells=n, n_edges=n, nz=nz, n_edges_pad=n + 1, zz_d=cp.ones((nz, n), "f"))
        slot = NS(is_clear_air=ci >= 0, z_obs=one * 0, weight=one, inv_sigma=one / np.float32(2.6),
                  interp=GpuObsInterp3D(n, nz, ci, ci, ci, one, one * 0, one * 0, ci * 0 + 21, ci * 0 + 22, one, one * 0))
        a = cp.ones((n, nz), "f")
        costs, slopes, steps = [], [], np.linspace(1.4e-6, 8.e-6, 53)          # rain, 2 dBZ to over 5
        for q in steps:
            state = {k: cp.full((nz, n + 1), v, "f") for k, v in (("rho", 1.), ("rho_theta", 300.), ("rho_u", 0.))}
            state["rho_w"] = cp.zeros((nz + 1, n + 1), "f")
            state["scalars"] = cp.zeros((8, nz, n + 1), "f")
            state["scalars"][2] = np.float32(q) * (1 + .2 * cp.arange(n + 1, dtype="f") / n)
            c, g = eval_prog_state_obs_and_cotangent(
                model, state, z_slot=slot, vr_slot=None, rh_slot=None, asos_slot=None, n0r_cnz=a * 8e6, n0g_cnz=a * 4e6,
                rhog_cnz=a * 400, w_z=0., w_clear=1., huber_z=3.5)
            costs.append(c["Jo_nexrad_clear"])
            slopes.append(float((g["scalars"][2, :, :n] * (1 + .2 * cp.arange(n, dtype="f") / n)).sum(dtype="d")))
        costs, slopes = np.array(costs), np.array(slopes)
        self.assertEqual(costs[0], 0.)
        self.assertGreater(costs[-1], 15.)
        from_slopes = np.cumsum(np.r_[0., .5 * (slopes[1:] + slopes[:-1]) * np.diff(steps)])
        print("clear-air cost", costs.round(3).tolist(), "from its slope", from_slopes.round(3).tolist())
        self.assertLess(abs(costs - from_slopes).max(), .02 * costs[-1])

    def test_a_weak_echo_box_holds_the_model_at_5_dbz(self):
        """A box whose mean is under 5 dBZ costs nothing while the model is under 5 dBZ and pulls it down above, from zero on."""
        import cupy as cp
        from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D
        from woof_rda.engines.fourdvar.obs_and_b_gpu import eval_prog_state_obs_and_cotangent

        n, nz = 400, 59
        ci = cp.arange(n, dtype="i")
        one = cp.ones(n, dtype="f")
        model = NS(n_cells=n, n_edges=n, nz=nz, n_edges_pad=n + 1, zz_d=cp.ones((nz, n), "f"))
        slot = NS(is_clear_air=ci < 0, z_obs=one * 2, weight=one, inv_sigma=one / np.float32(3.2),
                  interp=GpuObsInterp3D(n, nz, ci, ci, ci, one, one * 0, one * 0, ci * 0 + 21, ci * 0 + 22, one, one * 0))
        a = cp.ones((n, nz), "f")

        def cost(q, **kw):
            state = {k: cp.full((nz, n + 1), v, "f") for k, v in (("rho", 1.), ("rho_theta", 300.), ("rho_u", 0.))}
            state["rho_w"] = cp.zeros((nz + 1, n + 1), "f")
            state["scalars"] = cp.zeros((8, nz, n + 1), "f")
            state["scalars"][2] = np.float32(q)
            c, g = eval_prog_state_obs_and_cotangent(
                model, state, z_slot=slot, vr_slot=None, rh_slot=None, asos_slot=None, n0r_cnz=a * 8e6, n0g_cnz=a * 4e6,
                rhog_cnz=a * 400, w_z=1., w_clear=1., huber_z=3.5, **kw)
            return c["Jo_nexrad_z"], float(g["scalars"][2, :, :n].sum(dtype="d"))

        self.assertEqual(cost(0.), (0., 0.))
        self.assertEqual(cost(1.e-6), (0., 0.))                            # 1.3 dBZ
        steps = np.linspace(1.e-6, 1.2e-5, 45)                             # through 5 dBZ to about 14
        both = np.array([cost(q) for q in steps])
        self.assertGreater(both[-1, 0], 100.)
        self.assertGreater(both[-1, 1], 0.)
        from_slopes = np.cumsum(np.r_[0., .5 * (both[1:, 1] + both[:-1, 1]) * np.diff(steps)])
        print("weak echo cost", both[:, 0].round(2).tolist(), "from its slope", from_slopes.round(2).tolist())
        self.assertLess(abs(both[:, 0] - from_slopes).max(), .02 * both[-1, 0])
        self.assertAlmostEqual(cost(1.2e-5, pos_z_mult=1.65, neg_z_mult=.8)[0] / both[-1, 0], 1.65, places=4)

    def test_beam_mean_transpose(self):
        """<H x, y> = <x, H' y> for the radial wind's read of the model, on random profiles and weights."""
        import cupy as cp
        from woof_rda.engines.fast.multi_radar_obs_gpu import BeamInterp3D, GpuObsInterp3D

        rng = np.random.default_rng(5)
        cells, nz, reports = 500, 59, 3000
        i = lambda hi: cp.asarray(np.repeat(rng.integers(0, hi, reports), 5).astype("i4"))
        w = rng.random((3, reports)); w = (w / w.sum(0)).repeat(5, axis=1).astype("f4")
        k = rng.integers(0, nz - 1, 5 * reports).astype("i4")
        up = rng.random(5 * reports).astype("f4")
        points = GpuObsInterp3D(5 * reports, nz, i(cells), i(cells), i(cells), *(cp.asarray(a) for a in w),
                                cp.asarray(k), cp.asarray(k + 1), cp.asarray(1 - up), cp.asarray(up))
        node = rng.random((reports, 5)); beam = BeamInterp3D(points, node / node.sum(1, keepdims=True))
        x = cp.asarray(rng.normal(size=(cells, nz)).astype("f4")); y = cp.asarray(rng.normal(size=reports).astype("f4"))
        back = cp.zeros((cells, nz), "f")
        beam.adj(y, back)
        a = float((beam.fwd(x).astype("d") * y).sum()); b = float((x.astype("d") * back).sum())
        print("beam mean transpose", a, b, abs(a - b) / abs(a))
        self.assertLess(abs(a - b), 2e-6 * float(abs(beam.fwd(x).astype("d") * y).sum()))

    def test_glm_density(self):
        self.probe("glm_slot", "rho", .004)

    def test_glm_graupel_floor(self):
        self.probe("glm_slot", 5, .00001, qg=-.0001, flat=True)

    def test_rh_density_ice(self):
        self.probe("rh_slot", "rho", .0005, q=.00008)

    def test_rh_pressure_blend(self):
        self.probe("rh_slot", "rho_theta", .125, rt=280., q=.0006)

    def test_rh_vapour_floor(self):
        self.probe("rh_slot", 0, 1.e-5, q=-.001, flat=True)

    def test_abi_saturation(self):
        self.probe("abi_wv", "rho_theta", .125, q=.00008)

    def test_abi_vapour(self):
        self.probe("abi_wv", 0, .00002, q=.002)

    def test_abi_density(self):
        self.probe("abi_wv", "rho", .004, q=.0005)

    def test_z_snow(self):
        self.probe("z_slot", "rho_theta", .25)

    def test_z_warm_density(self):
        self.probe("z_slot", "rho", .002, rt=310.)


if __name__ == "__main__":
    unittest.main()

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
        state = {k: cp.full((nz, n+1), v, "f") for k, v in (("rho", 1.), ("rho_theta", rt), ("rho_u", 0.))}
        state["rho_w"] = cp.full((nz+1, n+1), .6, "f")
        sc = state["scalars"] = cp.zeros((6, nz, n+1), "f")
        sc[0], sc[4], sc[5] = q, .001, qg
        target = sc[key] if isinstance(key, int) else state[key]
        start = float(target[0, 0])
        slot = NS(cell_idx=ci, lev_idx=ci*0+21, n_obs=n, fed=one*8, weight=one,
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

    def test_abi_rh_clipped(self):
        self.probe("abi_wv", 0, .0001, q=.01)

    def test_z_snow(self):
        self.probe("z_slot", "rho_theta", .25)

    def test_z_warm_density(self):
        self.probe("z_slot", "rho", .002, rt=310.)


if __name__ == "__main__":
    unittest.main()

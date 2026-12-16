"""Nonzero sensitivities of the inner physics to recovered thermodynamics."""
import json
import os
import unittest


class ColumnGradients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
            ready = cp.cuda.runtime.getDeviceCount() > 0
        except (ImportError, RuntimeError):
            ready = False
        if not ready:
            raise unittest.SkipTest("needs CUDA")
        cls.n = int(os.environ.get("WOOF_RDA_TEST_COLUMNS", "64"))
        print(cp.cuda.runtime.getDeviceProperties(0)["name"], cp.__version__, cls.n, 59)

    def compare(self, module, args, gradients, field, index, step, select):
        import cupy as cp
        def sample(h):
            data = list(args)
            data[index] = data[index] + cp.float32(h)
            return float(select(module.forward(*data)).sum(dtype='d'))
        plus, minus = sample(step), sample(-step)
        fd = (plus - minus) / (2 * step)
        ad = float(gradients[field].sum(dtype='d')) if field in gradients else 0.
        rel = abs(fd - ad) / max(abs(fd), abs(ad), 1.e-15)
        print(json.dumps(dict(operator=type(module).__name__, field=field, step=step,
                              plus=plus, minus=minus, fd=fd, ad=ad, relative=rel)), flush=True)
        self.assertNotEqual(fd, 0.)
        self.assertLess(rel, .005)

    def test_radiation(self):
        import cupy as cp
        from woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad import RadiationF32Adjoint
        r = RadiationF32Adjoint(59, self.n, self.n, 25.)
        z = cp.ones((59, self.n), 'f')
        o = cp.ones(self.n, 'f')
        t = 300. - cp.arange(59, dtype='f')[:, None] * 1.8
        args = [z*t, z*.00012, z*.000002, z*.000002, z*.000002, z*.000002,
                z*.72, z*.92, z*300, z*2300, o*295, o*.6, o]
        g = r.adjoint(*args, z*0, o*0, o)
        for key, i, h in [('rho', 6, .01), ('exner', 7, .003), ('dp', 9, 90.)]:
            with self.subTest(field=key):
                self.compare(r, args, g, key, i, h, lambda y: y[2])

    def test_land(self):
        import cupy as cp
        from woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad import RucLsmF32Adjoint
        r = RucLsmF32Adjoint(self.n, self.n, 25.)
        o = cp.ones(self.n, 'f')
        args = [o*301, o*292, o*290, o*500, o*350, o*.06, o*293, o*.004,
                o*1.1, o*94000, o*.99, o*150, o*.18, o*.24, o*.5, o, o]
        g = r.adjoint(*args, o, o*0)
        for key, i, h in [('rho0', 8, .04), ('p0', 9, 600.)]:
            with self.subTest(field=key):
                self.compare(r, args, g, key, i, h, lambda y: y[0])

    def test_mixing(self):
        import cupy as cp
        from woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad import PblSfclayF32Adjoint
        r = PblSfclayF32Adjoint(28, self.n, self.n, 25.)
        z = cp.ones((28, self.n), 'f')
        o = cp.ones(self.n, 'f')
        zm = 150. + cp.arange(28, dtype='f')[:, None] * 300.
        # With identical columns the 2 m temperature difference rounds to
        # the same multiple of a single float32 spacing at every point.
        skin = cp.linspace(294., 296., self.n, dtype='f')
        args = [z*8, z*2, z*298, z*.005, z, z*95000, z*.985, z*zm, z*300,
                skin, o*.30, o*.5, o*0, o*.1, o]
        g = r.adjoint(*args, z*0, z*0, z*0, z*0, a_t2m=o)
        for key, i, h in [('rho', 4, .05), ('pres', 5, 70.), ('exner', 6, .005)]:
            with self.subTest(field=key):
                self.compare(r, args, g, key, i, h, lambda y: y["t2m"])


if __name__ == "__main__":
    unittest.main()

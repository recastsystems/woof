# SPDX-License-Identifier: Apache-2.0
"""Cloud radius branches must be selected by the forward predicates."""
import unittest

try:
    import cupy as cp
    GPU = cp.cuda.runtime.getDeviceCount() > 0
except (ImportError, RuntimeError):
    GPU = False


@unittest.skipUnless(GPU, "requires CUDA")
class RadiusGradient(unittest.TestCase):
    def seed(self, scheme):
        from woof.ad.regional import seams
        from woof.ad.regional.recorder import Recorder
        from woof.core.rrtmgp import cloudy_background_radii

        rec = Recorder({})
        rec.active = True
        c = cp.array([[7.5, 7.5, 7.5]], cp.float32)
        i = cp.array([[3., 10., 2.]], cp.float32)
        t = cp.full_like(i, 239.5)
        args = (c, i, cp.array([[1, 1, 0]], cp.float32), t, cp.ones(1))
        kw = dict(scheme=scheme, supplied_liquid=cp.array([[True, False, True]]))
        seams.set_recorder(rec)
        try:
            out = seams._hook_bg_radii(cloudy_background_radii, *args, **kw)
        finally:
            seams.set_recorder(None)
            rec.active = False
        for a in out:
            rec.add_grad(a, cp.ones_like(a, dtype=cp.float64))
        rec.reverse()
        return tuple(rec.grad_view(a) for a in (c, i, t)), args, kw

    def test_table_temperature(self):
        from woof.core.rrtmgp import cloudy_background_radii

        (_, gi, gt), args, kw = self.seed("thompson")
        c, i, f, t, land = args
        def ice(dt):
            return cloudy_background_radii(c, i, f, t + dt, land, **kw)[1]
        fd = (ice(.125) - ice(-.125)) * 4
        self.assertGreater(float(fd[0, 0]), .01)
        cp.testing.assert_allclose(gt, fd, atol=3e-5, rtol=0)
        cp.testing.assert_array_equal(gi, [[0, 1, 1]])

    def test_supplied_equal_input(self):
        (gc, gi, _), _, _ = self.seed("p3")
        cp.testing.assert_array_equal(gc, [[0, 1, 1]])
        cp.testing.assert_array_equal(gi, [[1, 1, 1]])


if __name__ == "__main__":
    unittest.main()

"""The regional adjoint's held switches and host checkpoints on a card.

Breakage this prevents: a held switch that changes the recorded forward (the
end state of a window must be the engine's, byte for byte, whatever is held);
a held handler that is not the transpose of its held tangent-linear (G2); a
held window whose gradient does not repeat or gives non-zero for a zero seed;
host-memory checkpoints that change the gradient (host, card and the recording
of the whole window must agree byte for byte).
"""
import subprocess
import sys
import textwrap

from conftest import requires_gpu

ALL = ("pbl_top", "cloud_top_mixing", "limiters", "microphysics", "radiation")


@requires_gpu
def test_host_checkpoints_equal_card_checkpoints_and_the_recording():
    import cupy  # noqa: F401
    code = textwrap.dedent("""
        import numpy as np
        from woof.ad import regional
        from woof.ad.regional import cases as C, session
        regional.attach()
        st0, cfg = C.build_case("storm32-diff6off", spinup=37)
        snap = C.snapshot(st0)
        rng = np.random.default_rng(21)
        seeds = {"thp": rng.standard_normal(st0.thp.shape), "u": rng.standard_normal(st0.u.shape)}
        for kw in ({}, {h: "held" for h in %r}):
            g = session.Adjoint(C.snapshot(snap), cfg, held_radiation="allow", **kw).gradient(6, seeds)
            gc = session.Adjoint(C.snapshot(snap), cfg, held_radiation="allow", **kw).gradient(6, seeds, slots=3)
            a = session.Adjoint(C.snapshot(snap), cfg, held_radiation="allow", checkpoints="host", **kw)
            gh = a.gradient(6, seeds, slots=3)
            assert a.info["checkpoints"] == "host"
            for f in g:
                b = g[f].get().view(np.uint8)
                assert np.array_equal(b, gc[f].get().view(np.uint8)), (kw, f, "card")
                assert np.array_equal(b, gh[f].get().view(np.uint8)), (kw, f, "host")
        print("ok")
    """ % (ALL,))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]


@requires_gpu
def test_held_switches_leave_the_forward_and_hold_the_transpose():
    import cupy  # noqa: F401
    code = textwrap.dedent("""
        import cupy
        import numpy as np
        from woof.ad import regional
        from woof.ad.regional import cases as C, session
        from woof.ad.regional.gates import kernel_dot_tests
        rec = regional.attach()
        st0, cfg = C.build_case("storm32")
        snap = C.snapshot(st0)
        held = %r
        kw = {h: "held" for h in held}
        seeds = {"thp": np.ones(st0.thp.shape) / st0.thp.size}
        plain = session.Adjoint(C.snapshot(snap), cfg, held_radiation="allow")
        g0 = plain.gradient(3, seeds)
        a = session.Adjoint(C.snapshot(snap), cfg, **kw)
        g1 = a.gradient(3, seeds)
        for f in session.PROGNOSTIC:
            x0 = session.get_field(plain.state, f).get().view(np.uint8)
            x1 = session.get_field(a.state, f).get().view(np.uint8)
            assert np.array_equal(x0, x1), f
        assert set(a.info["held"]) == set(held), a.info
        assert any(k.startswith("thompson_") for k in a.info["held_launches"]), a.info
        assert all(np.isfinite(v.get()).all() for v in g1.values())
        g2 = session.Adjoint(C.snapshot(snap), cfg, **kw).gradient(3, seeds)
        assert all(np.array_equal(g1[f].get().view(np.uint8), g2[f].get().view(np.uint8)) for f in g1)
        gz = session.Adjoint(C.snapshot(snap), cfg, **kw).gradient(3, {"thp": np.zeros(st0.thp.shape)})
        assert all(int(cupy.count_nonzero(v)) == 0 for v in gz.values())
        _, jvp, _ = session.load_handlers()
        jvp.update(session.held_jvp_handlers(held))
        rec.capture = True
        rec.captures = {}
        try:
            session.Adjoint(C.snapshot(snap), cfg, **kw).gradient(1, {"thp": np.zeros(st0.thp.shape)})
        finally:
            rec.capture = False
        caps = {k: v for k, v in rec.captures.items() if k in ("ysu_column", "pd_renorm_apply")}
        assert set(caps) == {"ysu_column", "pd_renorm_apply"}, sorted(rec.captures)
        r = kernel_dot_tests(caps, jvp, constants=session.constant_arguments())
        assert all(v["holds"] for v in r.values()), r
        print("ok")
    """ % (ALL,))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]

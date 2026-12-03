"""The regional adjoint's large-eddy configuration on a card, with the other opt-in options.

Breakage this prevents: an option spelled "exact" that is not the default byte for byte; the LES kernel
stabilisers and the held switches or the derivative-only options dropping one another when both are on (the
gradient with all three must differ from each alone, repeat to the byte, and equal its checkpointed form);
the large-eddy configuration running on a card architecture it was not proven on without the override.
"""
import subprocess
import sys
import textwrap

from conftest import requires_gpu


@requires_gpu
def test_les_options_compose_with_held_switches_and_regularisation():
    import cupy  # noqa: F401
    code = textwrap.dedent("""
        import numpy as np
        from woof.ad import kernels, regional
        from woof.ad.regional import cases as C, session
        from woof.ad.regional.options import Regularisation
        from woof.ad.regional import proven as P
        arch = kernels.card_arch()
        # the regional suite's own families are judged by attach (test_ad_regional_proven); this test is the LES one
        rec = regional.attach(allow_unproven_arch=True)
        st0, cfg = C.build_case("les48-smag-thompson")
        snap = C.snapshot(st0)
        proven = arch in P.proven_on("les")
        if not proven:
            try:
                session.Adjoint(C.snapshot(snap), cfg)
                raise SystemExit("an LES adjoint ran on an unproven architecture without the override")
            except kernels.UnprovenArchitecture as e:
                assert "large-eddy" in str(e) and arch in str(e), e
        allow = not proven
        rng = np.random.default_rng(5)
        seeds = {f: rng.standard_normal(getattr(st0, f).shape) for f in ("u", "w", "thp")}

        def grad(n=2, slots=None, **kw):
            a = session.Adjoint(C.snapshot(snap), cfg, allow_unproven_arch=allow, **kw)
            g = a.gradient(n, seeds, slots=slots)
            return {f: v.get() for f, v in g.items()}, a.info

        def same(g, h):
            return set(g) == set(h) and all(np.array_equal(g[f].view(np.uint8), h[f].view(np.uint8)) for f in g)

        g0, i0 = grad()
        assert i0["card_arch"] == arch and "approximate" not in i0 and "held" not in i0, i0
        # cloud water is seeded and reported by default (the refusal was a kink of the forward, lifted);
        # cloud_water="refuse" still leaves it out by name
        assert "qg" in g0 and "qc" in g0 and "refused_responses" not in i0, (sorted(g0), i0)
        gq, iq = grad(cloud_water="refuse")
        assert "qc" not in gq and iq["refused_responses"].keys() == {"qc"}, (sorted(gq), iq)
        spelled, _ = grad(sgs_k="exact", eddy_viscosity="exact", filter6="exact", lowpass="exact",
                          damping="exact", pbl_top="exact", cloud_top_mixing="exact", limiters="exact",
                          microphysics="exact", radiation="exact", regularisation=Regularisation())
        assert same(g0, spelled), "an option spelled exact changed the gradient"
        stab = dict(sgs_k="held", eddy_viscosity=4.0, damping=60.0)
        held = dict(microphysics="held", limiters="held")
        reg = Regularisation(diff6_limiter_width=2.0)
        gs, _ = grad(**stab)
        gh, ih = grad(**held)
        gr, _ = grad(regularisation=reg)
        gall, iall = grad(**stab, **held, regularisation=reg)
        assert set(iall["approximate"]) == {"sgs_k", "eddy_viscosity", "damping"}, iall
        assert set(iall["held"]) == {"microphysics", "limiters"}, iall
        for name, other in (("exact", g0), ("stabilisers only", gs), ("held only", gh), ("regularisation only", gr)):
            assert not same(gall, other), "all three on equals " + name + ": an option was dropped"
        again, _ = grad(**stab, **held, regularisation=reg)
        assert same(gall, again), "the composed gradient does not repeat"
        ck, ick = grad(slots=1, **stab, **held, regularisation=reg)
        assert same(gall, ck), "the composed gradient differs through the checkpoint schedule"
        assert rec.handlers is session.attached().handlers
        print("ok", arch, "proven" if proven else "allowed")
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    assert "ok" in proc.stdout

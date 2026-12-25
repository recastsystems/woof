"""The digital filter's backward pass advects with WRF's sign of the time step.

The breakage these prevent: WRF module_advect_em.F multiplies the upwind
dissipation of every odd-order flux (flux3, flux5) and the side of its WENO
stencil by ``sign(1,time_step)``.  Our advection kernels did not, so in the
backward pass of dfi_opt 2 and 3 (dt < 0) that dissipation amplified
grid-scale noise instead of damping it: on real 3 km starts theta reached
323 K and then not-a-number within 240 s of the start.  The backward tier of
the advection unit carries the sign; the unit's text on disk, and so every
forward compile, is unchanged.  No card: the GPU half is
tests/test_dfi_backward_advection_gpu.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from woof.core import kernels

TIER = (("GPUWM_ADV_TIME_REVERSED", 1),)


def _undo(text):
    for old, new, _count in kernels.TIME_REVERSED_UPWIND_EDITS["advection"]:
        text = text.replace(new, old)
    return text


@pytest.mark.parametrize("base", [(), (("GPUWM_ADVECTION_RECIPROCAL", 1),),
                                  (("GPUWM_HORDER", 3),), (("GPUWM_WENO_MOM", 1),)],
                         ids=["fifth", "reciprocal", "third", "weno"])
def test_the_backward_tier_differs_from_the_forward_unit_only_in_the_sign(base):
    forward = kernels.module_source_int_defines("advection", base)
    backward = kernels.module_source_int_defines("advection", base + TIER)
    line = "#define GPUWM_ADV_TIME_REVERSED 1"
    assert backward.count(line) == 1 and backward != forward
    assert _undo(backward).replace(("\n" if base else "") + line, "", 1) == forward


def test_every_upwind_dissipation_of_the_unit_is_signed():
    """WRF's sign(1,time_step) sites in our unit: none is left forward-signed."""
    backward = kernels.module_source_int_defines("advection", TIER)
    assert backward.count("(-fabsf(vel))") == 6
    assert backward.count("(-copysignf(1.0f, vel))") == 4
    assert backward.count("(-copysignf(1.0f,vel))") == 1
    stripped = (backward.replace("(-fabsf(vel))", "").replace("(-copysignf(1.0f, vel))", "")
                .replace("(-copysignf(1.0f,vel))", ""))
    assert "fabsf(vel)" not in stripped
    assert "copysignf(1.0f, vel)" not in stripped and "copysignf(1.0f,vel)" not in stripped
    # WENO picks the other side: WRF tests vel*sign(1,time_step) >= 0.
    assert "bool positive = vertical ? vel >= 0.0f : -vel >= 0.0f;" in backward


def test_the_forward_unit_is_the_text_on_disk():
    """No forward compile changes: source pins and GPU receipts stay valid."""
    disk = (kernels._KDIR / "advection.cu").read_text(encoding="utf-8")
    for old, new, count in kernels.TIME_REVERSED_UPWIND_EDITS["advection"]:
        assert disk.count(old) == count and new not in disk
    forward = kernels.module_source("advection")
    assert "(-fabsf(vel))" not in forward
    assert kernels.time_reversed_upwind("advection", "fabsf(vel)", ()) == "fabsf(vel)"


def test_a_unit_without_a_backward_form_refuses_the_tier():
    with pytest.raises(ValueError, match="has no backward"):
        kernels.module_source_int_defines("mono_advection", TIER)


# The positive-definite transport (moist_adv_dfi_opt = 1, WRF advect_scalar_pd):
# the backward pass moves water vapour with it.  Before 3.0.19 the pair was
# refused by name because pd_advection.cu had no backward tier.

def _undo_pd(text):
    for old, new, _count in kernels.TIME_REVERSED_UPWIND_EDITS["pd_advection"]:
        text = text.replace(new, old)
    return text


@pytest.mark.parametrize("base", [(), (("GPUWM_HORDER", 3),)], ids=["fifth", "third"])
def test_the_pd_backward_tier_differs_from_the_forward_unit_only_in_the_sign(base):
    forward = kernels.module_source_int_defines("pd_advection", base)
    backward = kernels.module_source_int_defines("pd_advection", base + TIER)
    line = "#define GPUWM_ADV_TIME_REVERSED 1"
    assert backward.count(line) == 1 and backward != forward
    assert _undo_pd(backward).replace(("\n" if base else "") + line, "", 1) == forward


def test_every_upwind_dissipation_of_the_pd_unit_is_signed():
    """WRF advect_scalar_pd's sign(1,time_step) sites: pd_flux5 (and its third-order
    tier), pd_flux3, pd_flux5v and pd_flux3h, in the exact-C and default forms."""
    backward = kernels.module_source_int_defines("pd_advection", TIER)
    assert backward.count("(-fabsf(vel))") == 4
    assert backward.count("(-copysignf(1.0f, vel))") == 4
    assert backward.count("(-copysignf(1.0f,vel))") == 1
    stripped = (backward.replace("(-fabsf(vel))", "").replace("(-copysignf(1.0f, vel))", "")
                .replace("(-copysignf(1.0f,vel))", ""))
    assert "fabsf(vel)" not in stripped
    assert "copysignf(1.0f, vel)" not in stripped and "copysignf(1.0f,vel)" not in stripped
    # The donor-cell flux follows the signed Courant number (vel*dt) by itself, as WRF's.
    assert "cr + fabsf(cr)" in backward


def test_the_pd_forward_unit_is_the_text_on_disk():
    disk = (kernels._KDIR / "pd_advection.cu").read_text(encoding="utf-8")
    for old, new, count in kernels.TIME_REVERSED_UPWIND_EDITS["pd_advection"]:
        assert disk.count(old) == count and new not in disk
    assert "(-fabsf(vel))" not in kernels.module_source("pd_advection")


def test_the_fast_pd_unit_and_the_open_edge_step_take_the_same_tier():
    """Both are built on the pd_advection unit's text: their backward form is its backward text."""
    from woof.core import dycore_fast, open_pd_fct

    forward = dycore_fast.unit_source("pd_advection_fast")
    backward = dycore_fast.unit_source("pd_advection_fast", time_reversed=True)
    assert "(-fabsf(vel))" not in forward
    assert _undo_pd(backward) == forward
    assert backward.count("(-fabsf(vel))") == 4 and backward.count("(-copysignf(1.0f, vel))") == 4
    with pytest.raises(ValueError, match="has no backward"):
        dycore_fast.unit_source("smag_deform_fast", time_reversed=True)
    assert _undo_pd(open_pd_fct.unit_source(time_reversed=True)) == open_pd_fct.unit_source()
    assert "(-fabsf(vel))" not in open_pd_fct.unit_source()


def test_the_pd_launcher_takes_the_tier_only_inside_a_backward_step(monkeypatch):
    from woof.core import advection, moist

    asked = []

    def fake_defines(name, func, defines, *a, **k):
        asked.append((name, func, tuple(defines)))
        return lambda *a, **k: None

    def fake_plain(name, func, *a, **k):
        asked.append((name, func, ()))
        return lambda *a, **k: None

    monkeypatch.setattr(moist, "get_kernel_int_defines", fake_defines)
    monkeypatch.setattr(moist, "get_kernel", fake_plain)
    np = pytest.importorskip("numpy")
    shape = (2, 7, 7)

    monkeypatch.setattr(moist, "cp", SimpleNamespace(
        asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype),
        ascontiguousarray=np.ascontiguousarray, broadcast_to=np.broadcast_to,
        ones=lambda s, dtype=None: np.ones(s, dtype=dtype)))
    q = np.zeros(shape, dtype=np.float32)
    coord = SimpleNamespace(c1h=[1, 1], c2h=[0, 0], rdnw=[1, 1], fnm=[.5] * 3, fnp=[.5] * 3)
    bufs = (None,) * 6
    for horder, base in ((5, ()), (3, (("GPUWM_HORDER", 3),))):
        asked.clear()
        moist.launch_pd_fluxes(q, q, q, q, q, 1.0, coord, 3000.0, 3000.0, 20.0, *bufs, horder=horder)
        with advection.time_direction(-20.0):
            moist.launch_pd_fluxes(q, q, q, q, q, 1.0, coord, 3000.0, 3000.0, -20.0, *bufs, horder=horder)
        assert asked == [("pd_advection", "pd_fluxes", base),
                         ("pd_advection", "pd_fluxes", base + TIER)]


def test_a_moved_upwind_expression_stops_the_tier():
    text = kernels.module_source("advection").replace("fabsf(vel)", "fabsf(v)", 1)
    with pytest.raises(ValueError, match="expected 6 of 'fabsf\\(vel\\)'"):
        kernels.time_reversed_upwind("advection", text, TIER)


def test_the_launchers_take_the_tier_only_inside_a_backward_step():
    from woof.core import advection

    base = (("GPUWM_ADVECTION_RECIPROCAL", 1),)
    assert not advection.integrating_backward()
    assert advection._with_time_sign(base) == base
    with advection.time_direction(-7.5):
        assert advection.integrating_backward()
        assert advection._with_time_sign(base) == base + TIER
        with advection.time_direction(7.5):
            assert advection._with_time_sign(()) == ()
        assert advection.integrating_backward()
    assert not advection.integrating_backward()


def test_a_negative_step_runs_inside_the_backward_direction(monkeypatch):
    """dycore.step enters time_direction for dt < 0 whoever calls it."""
    from woof.core import advection, dycore, global_state

    seen = []
    monkeypatch.setattr(global_state, "advance",
                        lambda state, cfg: seen.append(advection.integrating_backward()))
    for dt in (-7.5, 7.5):
        dycore.step(object(), SimpleNamespace(dt=dt, polar=True))
    assert seen == [True, False]
    assert not advection.integrating_backward()


def test_the_rk3_graph_leaves_a_backward_step_to_the_launchers(monkeypatch):
    """Its pointer kernels are the forward tier."""
    from woof import numerics
    from woof.core import dycore, launch_observer, rk3_graph

    # Past the numerics, observer and acoustic checks, a forward step reads its
    # configuration further (this bare one has nothing more to read) ...
    monkeypatch.setattr(numerics, "mode", lambda *a, **k: "fast")
    monkeypatch.setattr(dycore, "WRF_EXACT", False)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    with pytest.raises(AttributeError):
        rk3_graph._rk3_graph_eligible(object(), SimpleNamespace(dt=7.5), True, None, None)
    # ... and a backward one is left to the ordinary launchers there.
    assert rk3_graph._rk3_graph_eligible(object(), SimpleNamespace(dt=-7.5), True, None, None) is False

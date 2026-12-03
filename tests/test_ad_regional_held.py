"""The regional adjoint's held switches: opt-in, named, placed where they say, and nothing else moves.

Breakage this prevents: a held switch that holds less than it says (an edit of
the generated YSU or limiter source that no longer lands, after the generator
or the handler changes) would compile a kernel whose derivative is neither the
exact one nor the documented approximation; the edit stops by name instead.
An unknown switch or value is refused before anything runs.  With every
switch "exact" the generated sources the kernels are built from are the files
on disk, unedited (the default derivative is unchanged).
"""
import pytest

from woof.ad.regional import suite


def _gen(mode):
    from woof.ad.regional.families.pbl_sfclay_noah import handlers as H
    return (H.GEN_DIR / f"ysu_480_{mode}.cu").read_text()


def test_the_switches_are_named_with_their_values_and_default_to_exact():
    import inspect
    from woof.ad.regional.session import Adjoint
    sig = inspect.signature(Adjoint.__init__)
    assert suite.HELD == ("exact", "held")
    assert suite.CHECKPOINTS == ("card", "host")
    for name in suite.HELD_SWITCHES:
        assert sig.parameters[name].default == "exact", name
    assert sig.parameters["checkpoints"].default == "card"
    assert set(suite.HELD_SWITCHES) == {"pbl_top", "cloud_top_mixing", "limiters", "microphysics", "radiation"}


@pytest.mark.parametrize("mode", ["ad", "tl"])
@pytest.mark.parametrize("held", [("pbl_top",), ("cloud_top_mixing",), ("pbl_top", "cloud_top_mixing")])
def test_each_ysu_hold_lands_once_in_both_generated_sources(mode, held):
    from woof.ad.regional.families.pbl_sfclay_noah.handlers import ysu_held_source
    code = _gen(mode)
    out = ysu_held_source(code, held)
    assert out != code
    if "pbl_top" in held:
        assert out.count("hpbl = ad_t(ad::ad_val(hpbl));") == 1
        assert out.count("vconvlim = ad_t(ad::ad_val(vconvlim));") == 1
        assert out.count("xkzh[_hk] = ad_t(ad::ad_val(xkzh[_hk]));") == 1
    if "cloud_top_mixing" in held:
        assert out.count("topdown_radsum = ad_t(ad::ad_val(topdown_radsum));") == 1
    # only lines are added: removing them gives the file on disk back
    import re
    stripped = re.sub(r"\n {4}for \(int _hk = 0; _hk < nz; \+\+_hk\) \{\n(?: {8}\w+\[_hk\] = ad_t\(ad::ad_val\(\w+\[_hk\]\)\);\n)+ {4}\}",
                      "", out)
    stripped = re.sub(r"\n *\w+ = ad_t\(ad::ad_val\(\w+\)\);", "", stripped)
    assert stripped == code


def test_a_ysu_hold_whose_anchor_moved_stops_by_name():
    from woof.ad.regional.families.pbl_sfclay_noah.handlers import ysu_held_source
    code = _gen("ad").replace("        ad_t vconvlim = ysu_min(vconvnew, 1.0f);\n", "")
    with pytest.raises(RuntimeError, match="pbl_top='held'"):
        ysu_held_source(code, ("pbl_top",))


def test_the_limiter_hold_lands_once_in_the_tangent_kernel_only():
    from woof.ad.regional.families.acoustic_adv import pd_advection_ad as P
    anchor = "\n".join(P._HELD_ANCHOR_LINES) + "\n"
    assert P._CUDA_SRC.count(anchor) == 1
    start = P._CUDA_SRC.index("void pd_renorm_jvp(")
    assert P._CUDA_SRC.index(anchor) > start


def test_held_kernels_cover_the_schemes_they_name():
    assert suite.HELD_PREFIXES == {"microphysics": ("thompson_",), "radiation": ("rrtmgp_", "rls_")}
    from woof.ad.regional.session import _held_handlers
    assert _held_handlers(()) == {}
    assert set(_held_handlers(("pbl_top",))) == {"ysu_column"}
    assert set(_held_handlers(("limiters",))) == {"pd_renorm_apply"}
    assert _held_handlers(("microphysics", "radiation")) == {}


def test_the_door_refuses_an_unknown_switch_before_building_anything():
    from woof.ad.regional.door import sensitivity
    with pytest.raises(ValueError, match="no held switch"):
        sensitivity("storm32", 1, "thp", held=("convection",))

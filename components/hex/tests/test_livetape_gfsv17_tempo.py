# SPDX-License-Identifier: Apache-2.0
"""The live tape's twin of SA-TKE-EDMF as gfs_v17 runs it (units satmedmf_gfsv17_tempo_column_tl/_ad).

What these tests prevent: a twin of one forward applied to another.  The twin's entry carries the GFS v17 options and
ntke = ntrac - 1 by hand; the forward's options live in satmedmf.cu's SM_GFS_V17 block and the ntke edit in
woof.core.kernels._unit_text.  If either moves, the pins turn red here (and the kernels refuse at load)."""
import re

import pytest

pytest.importorskip("woof.core.kernels")

from woof.hex.ad.livetape import generate as G
from woof.hex.ad.livetape import kernels as K
from woof.hex.ad.livetape import gfs_v17_pbl as P

GFS_UNITS = ("satmedmf_gfsv17_tempo_column_tl", "satmedmf_gfsv17_tempo_column_ad")


def _gfs_options_from_forward():
    text = (G.engine_kernel_dir() / G.FORWARD_UNIT).read_text(encoding="utf-8")
    block = text.split("#ifdef SM_GFS_V17", 1)[1].split("#else", 1)[0]
    return dict(re.findall(r"#define SM_OPT_(\w+) (\S+)", block))


def test_generated_kernels_match_a_fresh_generation():
    assert G.check() == []


def test_twin_entry_carries_the_forward_gfs_v17_options_and_layout():
    opt = _gfs_options_from_forward()
    order = ("XKZM_M", "XKZM_H", "XKZM_S", "DSPFAC", "BL_UPFR", "BL_DNFR", "RLMX", "ELMX")
    for kind in ("tl", "ad"):
        entry = (G.TEMPLATES / f"satmedmf_gfsv17_tempo_column_{kind}_entry.cuh").read_text(encoding="utf-8")
        assert "1, km, ntrac, 2, 3, 4, ntrac - 1," in entry
        assert f"ad_t(dt), {opt['DSPHEAT']}, dusfc" in entry
        reals = ", ".join(f"ad_t({opt[k]})" for k in order)
        flat = " ".join(entry.split())
        assert reals.replace("  ", " ") in flat, reals
        assert f"{opt['SFC_RLM']}, {opt['TC_PBL']}, 1, dtend, dtidx" in flat
    # the engine unit gfs_v17 runs makes the same layout edit
    fwd = G.forward_unit_text(G.GFSV17_TEMPO_UNIT)
    assert fwd.startswith("#define SM_GFS_V17 1\n") and fwd.count("sm_satmedmfvdifq_run(1,km,ntrac,2,3,4,ntrac-1,") == 2


def test_pins_hold_on_this_engine():
    assert K.engine_mismatch(GFS_UNITS) == []
    assert K.engine_mismatch() == []
    assert P.forward_mismatch() == []


def test_a_changed_gfs_v17_forward_refuses_its_twin_only(monkeypatch):
    real = G.forward_unit_text
    monkeypatch.setattr(G, "forward_unit_text", lambda unit: real(unit).replace("#define SM_OPT_BL_DNFR 0.1", "#define SM_OPT_BL_DNFR 0.13"))
    assert K.engine_mismatch(GFS_UNITS) == ["satmedmf_gfsv17_tempo (compiled forward text)"]
    assert K.engine_mismatch() == []        # the tempo_edmf twin is not refused for a GFS v17 change


def test_a_changed_slot_binding_refuses_the_slot_twins(monkeypatch):
    texts = P.forward_texts()
    texts["gfs_v17_bind.GfsV17Bindings.pbl_generic_post"] += "# moved\n"
    monkeypatch.setattr(P, "forward_texts", lambda: texts)
    assert P.forward_mismatch() == ["gfs_v17_bind.GfsV17Bindings.pbl_generic_post"]
    with pytest.raises(K.LivetapeRefusal):
        P._refuse_if_moved()


def test_unknown_options_word_is_refused():
    with pytest.raises(K.LivetapeRefusal):
        K._option_units("gfs_v16")


def test_interface_tke_twin_is_a_transpose_pair():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    rng = cp.random.default_rng(3)
    tke = rng.random((55, 64)) * 2.0
    tke[::7] = 0.0                                   # some words on the 1e-9 floor
    dx, w = rng.standard_normal(tke.shape), rng.standard_normal(tke.shape)
    lhs = float((P.interface_tke_tangent(tke, dx) * w).sum())
    rhs = float((dx * P.interface_tke_adjoint(tke, w)).sum())
    assert abs(lhs - rhs) <= 1e-13 * max(abs(lhs), 1.0)


def test_held_diffusivity_option_is_named_and_marked():
    # the named approximation: the same column, with dku/dkt/dkq held once, after the last clamp of satmedmfvdifq.F:1292
    for kind in ("tl", "ad"):
        text = (K.KERNELS / f"satmedmf_gfsv17_tempo_heldk_column_{kind}.cu").read_text(encoding="utf-8")
        assert text.count("HELD (named approximation gfs_v17_tempo_heldk)") == 1
        assert f"satmedmf_gfsv17_tempo_heldk_column_{kind}(" in text
        exact = (K.KERNELS / f"satmedmf_gfsv17_tempo_column_{kind}.cu").read_text(encoding="utf-8")
        assert "HELD (named" not in exact
    assert K.OPTION_UNITS["gfs_v17_tempo_heldk"][0] == K.OPTION_UNITS["gfs_v17_tempo"][0]   # same forward
    with pytest.raises(RuntimeError):
        G._held_diffusivity("no anchor here")


def test_held_massflux_option_is_named_and_marked():
    for kind in ("tl", "ad"):
        text = (K.KERNELS / f"satmedmf_gfsv17_tempo_held_massflux_column_{kind}.cu").read_text(encoding="utf-8")
        assert text.count("HELD (named approximation gfs_v17_tempo_held_massflux)") == 1
        assert text.count("HELD (named approximation gfs_v17_tempo_heldk)") == 1
        assert text.count("HELD (gfs_v17_tempo_held_massflux): TVD limiter weight") == 2
        assert f"satmedmf_gfsv17_tempo_held_massflux_column_{kind}(" in text
        exact = (K.KERNELS / f"satmedmf_gfsv17_tempo_column_{kind}.cu").read_text(encoding="utf-8")
        assert "HELD (named" not in exact
    assert K.OPTION_UNITS["gfs_v17_tempo_held_massflux"][0] == K.OPTION_UNITS["gfs_v17_tempo"][0]
    assert K.OPTION_UNITS["held_massflux"] == K.OPTION_UNITS["gfs_v17_tempo_held_massflux"]
    with pytest.raises(RuntimeError):
        G._held_massflux("no anchor here")

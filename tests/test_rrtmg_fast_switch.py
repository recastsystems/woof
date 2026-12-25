"""GPUWM_RRTMG_FAST (fast legacy RRTMG): on by default in fast numerics for the legacy lane since
3.0.13, off with =0 or WOOF_FAST_DEFAULTS=0, refused by name under strict numerics, not gathered
by GPUWM_FWD_SPEED, and assembled from today's ordinary sources without touching them.

THE BREAKAGE THIS PREVENTS
--------------------------
* A restored (WOOF_FAST_DEFAULTS=0) or =0 forecast compiling the fast arithmetic: the ordinary
  shortwave and longwave module sources must not contain the fast kernels or words, and the
  switch must read False there; asking must not freeze the numerics mode.
* RRTMGP taking its fast form by default: that reach is opt-in by name only.
* A strict or WRF-exact proof run quietly getting the fast fluxes: by default the switch reads
  False there, and asked for by name it must raise, naming itself, under ``--numerics strict``
  and ``GPUWM_WRF_EXACT=1``.
* ``GPUWM_FWD_SPEED=1`` users silently getting new radiation values on upgrade: that switch's
  documented group does not include legacy RRTMG.
* An ordinary-source edit leaving the fast module half-assembled: every anchor the assembly uses
  must be found exactly once in today's sources, and a moved anchor must raise.
"""
from __future__ import annotations

import pathlib

import pytest

from woof.core import rrtmg_fast

KDIR = pathlib.Path(rrtmg_fast.__file__).resolve().parent / "kernels"


def _clear(monkeypatch, mode=None):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    for var in (rrtmg_fast.ENV, "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL", "WOOF_FAST_DEFAULTS",
                "GPUWM_WRF_EXACT", "GPUWM_NUMERICS"):
        monkeypatch.delenv(var, raising=False)
    # Inside one of ArWen's own doors (regional_speed.arwen_door_scope), where the defaults apply.
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    if mode is not None:
        monkeypatch.setenv("GPUWM_NUMERICS", mode)


def test_on_by_default_without_freezing_the_numerics_mode(monkeypatch):
    from woof import numerics
    _clear(monkeypatch)
    assert rrtmg_fast.enabled() is True
    assert rrtmg_fast.enabled(rrtmgp=True) is True
    assert numerics._mode is None
    monkeypatch.setenv(rrtmg_fast.ENV, "0")
    assert rrtmg_fast.enabled() is False and rrtmg_fast.enabled(rrtmgp=True) is False
    monkeypatch.delenv(rrtmg_fast.ENV)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    assert rrtmg_fast.enabled() is False and rrtmg_fast.enabled(rrtmgp=True) is False
    assert numerics._mode is None


def test_rrtmgp_takes_its_fast_form_by_name_with_the_defaults_off(monkeypatch):
    _clear(monkeypatch, mode="fast")
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    assert rrtmg_fast.enabled(rrtmgp=True) is False
    monkeypatch.setenv(rrtmg_fast.ENV, "1")
    assert rrtmg_fast.enabled(rrtmgp=True) is True


@pytest.mark.parametrize("how", ["strict", "wrf_exact", "adjoint"])
def test_on_by_default_is_silently_off_under_strict_numerics_and_the_adjoint(monkeypatch, how):
    from woof.core import launch_observer
    _clear(monkeypatch, mode="strict" if how == "strict" else None)
    if how == "wrf_exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    if how == "adjoint":
        monkeypatch.setattr(launch_observer, "OBSERVER", object())
    assert rrtmg_fast.enabled() is False


def test_on_in_fast_numerics(monkeypatch):
    _clear(monkeypatch, mode="fast")
    monkeypatch.setenv(rrtmg_fast.ENV, "1")
    assert rrtmg_fast.enabled() is True


def test_fwd_speed_does_not_turn_it_on(monkeypatch):
    _clear(monkeypatch, mode="fast")
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert rrtmg_fast.enabled() is False


@pytest.mark.parametrize("how", ["strict", "wrf_exact"])
def test_refused_by_name_under_strict_numerics(monkeypatch, how):
    _clear(monkeypatch, mode="strict" if how == "strict" else None)
    if how == "wrf_exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    monkeypatch.setenv(rrtmg_fast.ENV, "1")
    with pytest.raises(ValueError, match="GPUWM_RRTMG_FAST=1 is refused under strict numerics"):
        rrtmg_fast.enabled()


def _ordinary_sw_code():
    from woof.core import rrtmg_sw
    # The defines prefix is table data; the arithmetic anchors live in rrtmg_sw.cu.
    return "#define RSW_T_EXP_TBL 0\n" + (KDIR / "rrtmg_sw.cu").read_text(encoding="ascii"), rrtmg_sw


def test_shortwave_assembly_finds_every_anchor_once_and_leaves_the_file_alone():
    code, _ = _ordinary_sw_code()
    fast = rrtmg_fast.sw_fast_source(code)
    assert "rsw_spcvmc_fused_b" in fast and "rsw_spcvmc_fused_b" not in code
    assert "#define DV(a, b) __fdiv_rn((a), (b))" in fast
    assert "real zem1 = rsw_etbl(exp_tbl, ze1);" in fast and "zrpp" not in fast
    assert "return logf(x);" in fast and "return expf(x);" in fast
    ieee = rrtmg_fast.sw_fast_source(code, fast_math=False)
    assert "__fdividef" not in ieee.split("rsw_wsum32")[0]
    assert ieee.startswith(code)
    with pytest.raises(RuntimeError, match="anchor"):
        rrtmg_fast.sw_fast_source(code.replace("__device__ real rsw_exp(real x)\n{\n", "", 1))


def test_longwave_assembly_finds_every_anchor_once_and_leaves_the_ordinary_module_alone():
    from woof.core import rrtmg_lw
    ordinary = rrtmg_lw._gpu_source()
    assert "rlw_rtrn_march_accum_fused" not in ordinary
    assert "tid_u" not in ordinary
    fast = rrtmg_fast.lw_fast_source(ordinary)
    assert "rlw_rtrn_march_accum_fused" in fast
    assert "#define RLW_AD(a, b) ((a) + (b))" in fast
    assert "unsigned int tid_u = element >> 4;" in fast
    assert rrtmg_fast.lw_fast_source(ordinary, fast_math=False, int32_prologue=False) == (
        ordinary + "\n" + (KDIR / "rrtmg_fast_lw.cu").read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="anchor"):
        rrtmg_fast.lw_fast_source(ordinary.replace("__device__ float rlw_pow(float x, float y)\n{\n", "", 1))


def test_the_fast_fragments_are_not_globbed_into_the_ordinary_longwave_unit():
    """rrtmg_lw._gpu_source() appends every kernels/rrtmg_lw_*.cu: the fast fragment's name
    must stay outside that glob, or the default module would carry it."""
    assert not (KDIR / "rrtmg_fast_lw.cu").name.startswith("rrtmg_lw_")
    from woof.core import rrtmg_lw
    assert "rlw_rtrn_march_accum_fused" not in rrtmg_lw._gpu_source()


def test_fused_shared_memory_bound():
    # A card that grants 99 KiB a block on request (compute capability 8.9 and 12.0).
    limit = rrtmg_fast.sw_fused_limit_for(101376)
    assert limit == rrtmg_fast.SW_FUSED_SMEM_LIMIT
    assert rrtmg_fast.sw_fused_fits(50, limit) and rrtmg_fast.sw_fused_fits(108, limit)
    assert not rrtmg_fast.sw_fused_fits(109, limit)


def test_a_card_with_a_64_kib_ceiling_keeps_the_fused_kernel_where_it_fits(monkeypatch):
    """Compute capability 7.5 grants 64 KiB a block on request.  The request is that ceiling
    less the kernel's static shared memory, never the 96 KiB bound: asking for more fails the
    attribute call, which stopped the switch at its first shortwave call on such cards.  50
    layers (45,696 bytes) take the fused kernel; 80 layers (72,576) take the ordinary pair."""
    monkeypatch.setattr(rrtmg_fast, "_SW_LIMITS", {})
    monkeypatch.setattr(rrtmg_fast, "_optin_shared_bytes", lambda device: 65536)
    limit = rrtmg_fast.sw_fused_limit(device=0)
    assert limit == 65536 - rrtmg_fast.SW_FUSED_STATIC_SMEM
    assert rrtmg_fast.sw_fused_fits(50, limit)
    assert rrtmg_fast.sw_fused_fits(71, limit) and not rrtmg_fast.sw_fused_fits(72, limit)
    assert not rrtmg_fast.sw_fused_fits(80, limit)
    # A card granting no more than a launch gets unasked: the request is never below that.
    assert rrtmg_fast.sw_fused_limit_for(48 * 1024) == rrtmg_fast.SW_DEFAULT_DYNAMIC_SMEM


def test_the_shortwave_engine_asks_only_for_what_the_card_grants():
    """CudaSW._fast reads the card's limit and sets the attribute only above the unasked 48 KiB;
    the old unconditional request for 98,304 bytes is gone."""
    import inspect
    from woof.core import rrtmg_sw
    text = inspect.getsource(rrtmg_sw.CudaSW._fast)
    assert "rrtmg_fast.sw_fused_limit()" in text
    assert "if limit > rrtmg_fast.SW_DEFAULT_DYNAMIC_SMEM:" in text
    assert "rrtmg_fast.SW_FUSED_SMEM_LIMIT)" not in text


def test_the_32_bit_refusal_comes_before_any_fast_launch():
    """The fast module's band helpers index in 32 bits on every route; the chunk refusal sits
    before the chunk loop, not inside the fused march branch after the helpers ran."""
    import inspect
    from woof.core import rrtmg_lw
    text = inspect.getsource(rrtmg_lw.gpu_rrtmg_lw_batched_device)
    refusal = text.index("rrtmg_fast.LW_INT32_ELEMENTS")
    assert refusal < text.index("for c0 in range(0, ncol, chunk):")
    assert text.count("rrtmg_fast.LW_INT32_ELEMENTS") == 1

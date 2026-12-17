"""The Eulerian sedimentation reverse keeps its level arrays in pooled card memory, not on the per-thread stack (1.2.5).

The driver reserves a kernel's stack for every thread the card can run at once: 35,872 bytes a thread was 8.7 GiB on an
RTX 5090, outside CuPy's pool and whatever the mesh.
"""
from __future__ import annotations

import re

import pytest

pytest.importorskip("cupy")
pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")

from woof_rda.engines.fourdvar import fast_tempo_ad as F  # noqa: E402

KERNELS = ("cloud_ad", "ice_ad", "snow_ad", "graupel_eul_ad", "rain_eul_ad")


def _twin_source():
    from woof.ad.gfs_v17.analytical.tempo325_ad_fast import generate_fast_f32_source
    raw, _ = generate_fast_f32_source(check=True)
    return F._sedi_scratch_in_card_memory(F._patch_tempo_source_zero_tape(raw))


def _kernel(src, name):
    a = src.index(f"void __launch_bounds__(128) tempo_f32_sedi_{name}(")
    return src[a:src.find('extern "C" __global__', a)]


def test_the_eulerian_sedimentation_reverse_has_no_large_stack_arrays():
    src = _twin_source()
    for name in KERNELS:
        body = _kernel(src, name)
        assert "char* __restrict__ sedi_scr" in body and "SediScratch* W" in body, name
        assert not re.search(r"float [^;]*\[EUL_(MAX_CKPT|CKPT_STRIDE)\]\[TEMPO_NZP\]", body), name
    assert "D7 xr[TEMPO_NZP]" not in src and src.count("W->d7);") == 8


def test_a_changed_twin_source_is_refused_not_half_patched():
    from woof.ad.gfs_v17.analytical.tempo325_ad_fast import generate_fast_f32_source
    raw, _ = generate_fast_f32_source(check=True)
    src = F._patch_tempo_source_zero_tape(raw).replace("#define EUL_MAX_CKPT 8\n", "#define EUL_MAX_CKPT 9\n")
    with pytest.raises(RuntimeError, match="sedimentation source changed"):
        F._sedi_scratch_in_card_memory(src)


def test_stack_per_thread_on_the_card():
    import cupy as cp
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no card")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no card")
    module = cp.RawModule(code=_twin_source(), options=("-std=c++17", "-DTEMPO_NZ_MAX=59", "-DTEMPO_GEN=325", "-DSEDI_BLOCK=128"))
    sizes = {k: int(module.get_function(f"tempo_f32_sedi_{k}").local_size_bytes) for k in KERNELS}
    assert max(sizes.values()) <= 8192, sizes   # 35,872 bytes before


def test_the_eulerian_sedimentation_reverse_is_built_for_four_blocks_unless_switched_off(monkeypatch):
    src = _twin_source()
    monkeypatch.delenv("WOOF_RDA_TEMPO_SEDI_MIN_BLOCKS", raising=False)
    built = F._sedi_min_blocks(src)
    for name in KERNELS:
        assert f"void __launch_bounds__(128, 4) tempo_f32_sedi_{name}(" in built, name
    assert built.replace("__launch_bounds__(128, 4)", "__launch_bounds__(128)") == src
    monkeypatch.setenv("WOOF_RDA_TEMPO_SEDI_MIN_BLOCKS", "0")
    assert F._sedi_min_blocks(src) == src

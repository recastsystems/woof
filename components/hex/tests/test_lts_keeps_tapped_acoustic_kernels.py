"""The local-time-step interface keeps the acoustic momentum kernels it taps after the 0.7.0 speed fold.

THE BREAKAGE THIS PREVENTS (hex 0.7.0, perf/070-dycore-mynn-speed-2 a62c74fe1 merged at 681b4dc6b): the acoustic step
launched acoustic_ru_chunk_v841 or the fused damping kernels, so the interface tap on acoustic_ru_v841 (and, on a
limited-area mesh, on acoustic_ru_regional_v841 past sub-step 1) never fired."""
import inspect

from woof.hex import cuda_acoustic_v841 as acoustic
from woof.hex import cuda_driver, cuda_fullstep_lts_scalars


def test_a_tapped_cache_and_shape_reads_as_tapped(monkeypatch):
    shape = (("nlev", 55), ("nedges", 389), ("ncells", 129))
    cache = object()

    def tapped(*a, **k):
        return None

    tapped.lts_tapped = True
    monkeypatch.setitem(acoustic._KERNELS, (cache, "acoustic_ru_v841", shape), tapped)
    assert acoustic.ru_kernel_is_tapped(cache, shape)
    assert not acoustic.ru_kernel_is_tapped(object(), shape)
    assert not acoustic.ru_kernel_is_tapped(cache, (("nlev", 56), ("nedges", 389), ("ncells", 129)))


def test_the_tapped_step_launches_the_classic_kernel_and_refuses_fused_damping():
    source = inspect.getsource(acoustic.advance_acoustic_step_cuda_v841)
    # the tapped branch comes first (WOOF_HEX_ACOUSTIC_RU_CHUNK=0 shares it; the refusal of fused damping is the tap's)
    tapped = source.index("_ru_tapped = ru_kernel_is_tapped(kernel_cache, _ru_shape)")
    branch = source.index("if _ru_tapped or (not ru_chunk_enabled() and (fused_damp is None or small_step <= 1)):")
    assert tapped < branch < source.index("if _ru_tapped and fused_damp is not None:")
    assert source.index('_kernel("acoustic_ru_v841", kernel_cache, _ru_shape)') > branch
    assert branch < source.index('"acoustic_damp_and_ru_chunk_v841"') and branch < source.index('"acoustic_ru_chunk_v841"')


def test_the_tap_marks_its_driver_and_a_marked_driver_does_not_fuse():
    tap = inspect.getsource(cuda_fullstep_lts_scalars.tap_acoustic_momentum)
    assert tap.index("driver.lts_acoustic_tapped = True") < tap.index("regional = getattr(driver")
    driver = inspect.getsource(cuda_driver)
    fuse = driver.index("_fuse_damp_ru = (")
    assert driver.index('not getattr(self, "lts_acoustic_tapped", False)', fuse) < driver.index("_fused_damp_spec = None", fuse)

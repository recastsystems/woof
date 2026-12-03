"""Shape constants retain ABI, conditional signatures and generic source."""
import pytest
from woof.core.kernel_shape import FUNCTIONS, shape_defines, specialize_source
from woof.core.kernels import module_source


def test_generic_sources_are_untouched():
    for name in FUNCTIONS:
        source = module_source(name)
        assert specialize_source(name, source, ()) == source
        assert specialize_source(name, source, (("EXISTING_TIER", 128),)) == source
    assert shape_defines("advection", "advect_u", (44, 70, 120)) == ()


def test_conditional_signature_and_comments_keep_abi():
    source = '''// void advance_nested_phi_w(int nz) { misleading comment
void advance_nested_phi_w(
#if GPUWM_WRF_EXACT
 int nz, int ny, int nx, const float* muts)
#else
 int nz, int ny, int nx)
#endif
{ float x = 0; for (int k=0; k<nz; ++k) x += k; }
void advance_w_phi_msf(int nz,int ny,int nx) { return; }
void advance_mu_th_msf(int nz,int ny,int nx) { return; }
void advance_frame_phi_w_ring(int nz,int ny,int nx) { return; }
'''
    defs = shape_defines("acoustic", "advance_nested_phi_w", (44, 70, 120))
    shaped = specialize_source("acoustic", source, defs)
    assert shaped.count("int gpuwm_runtime_nz") == 5
    assert shaped.count("constexpr int nz = 44;") == 4
    assert "// void advance_nested_phi_w(int nz) { misleading comment" in shaped
    assert "for (int k=0; k<nz; ++k) x += k;" in shaped
    assert "const float* muts)" in shaped


@pytest.mark.parametrize("shape", [(0,70,120), (44,-1,120), (True,70,120), (44,70), (44,2**30,3)])
def test_invalid_shape_refused_before_compile(shape):
    with pytest.raises(ValueError):
        shape_defines("acoustic", "advance_mu_th_msf", shape)


def test_partial_shape_refused():
    with pytest.raises(ValueError, match="incomplete"):
        specialize_source("acoustic", "", (("GPUWM_SHAPE_NZ",44),))


def test_mynn_column_stride_past_int32_offsets_keeps_the_generic_kernel():
    # NVRTC 12.9 segfaults compiling mynn_pbl[MYNN_GSD41] once a constant
    # element offset of the 80 x (nz + 1) plume block reaches 2**31: 536,870
    # columns compile at nz = 49 and 536,871 crash (the 1232 x 1124 x 49
    # pre-warm, owed-merges 26 Nov 06:55Z).
    for name in ("mynn_pbl", "mynn_dmp_sibling", "mynn_pbl_v61"):
        func = FUNCTIONS[name][0]
        assert shape_defines(name, func, (49, 1, 536870)) != ()
        assert shape_defines(name, func, (49, 1, 536871)) == ()
        assert shape_defines(name, func, (49, 1, 1232 * 1124)) == ()
    # The forecast's own MYNN launches stay specialized at the chunk width.
    assert shape_defines("mynn_pbl", "mynn_dmp_mf_columns", (49, 1, 98304)) != ()
    # A whole-domain 3-D kernel keeps its shape at this size.
    assert shape_defines("acoustic", "advance_w_phi_msf", (49, 1124, 1232)) != ()

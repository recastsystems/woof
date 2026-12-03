"""CPU unit & contract tests for binary32 RRTMGP forward v2."""
from __future__ import annotations

import inspect
import pathlib
import re
import types

import pytest

from woof.core import gfs_radiation as gr
from woof.core import gfs_radiation_fast as grf


_FAST_CU = pathlib.Path(grf.__file__).resolve().parent / "kernels" / "gfs_rrtmgp_fast.cu"


def test_gfs_radiation_fast_run_default_clear_sky_matches_base():
    base_sig = inspect.signature(gr.GfsRadiation.run)
    fast_sig = inspect.signature(grf.GfsRadiationFast.run)
    assert base_sig.parameters["clear_sky"].default is True
    assert fast_sig.parameters["clear_sky"].default is True


def test_gfs_radiation_fast_rejects_double_precision(monkeypatch):
    from woof import numerics as _num
    monkeypatch.setattr(_num, "mode", lambda: "fast")
    with pytest.raises(ValueError, match="precision='single'"):
        grf.GfsRadiationFast(55, precision="double")


def test_gfs_radiation_fast_rejects_strict_numerics(monkeypatch):
    from woof import numerics as _num
    monkeypatch.setattr(_num, "mode", lambda: "strict")
    with pytest.raises(ValueError, match="strict"):
        grf.GfsRadiationFast(55, precision="single")


def test_v2_chunk_width_and_graph_switches(monkeypatch):
    monkeypatch.delenv("WOOF_RRTMGP_V2_CHUNK", raising=False)
    monkeypatch.delenv("WOOF_RRTMGP_V2_GRAPH", raising=False)
    assert grf._v2_chunk_width(327681, 55) == 16384
    assert grf._v2_chunk_width(655361, 55) == 16384
    assert grf._v2_chunk_width(163842, 127) == 8192
    assert grf._v2_chunk_width(512, 55) == 512
    assert grf._v2_graph_enabled() is True

    monkeypatch.setenv("WOOF_RRTMGP_V2_CHUNK", "24576")
    assert grf._v2_chunk_width(327681, 55) == 24576
    assert grf._v2_chunk_width(1025, 55) == 1025

    monkeypatch.setenv("WOOF_RRTMGP_V2_GRAPH", "0")
    assert grf._v2_graph_enabled() is False


def test_run_pool_dcyc2t3_v2_refuses_non_fast_backend():
    dummy_rad = object()
    assert grf.run_pool_dcyc2t3_v2(object(), object(), dummy_rad) is False


def test_attach_fast_merra2_binds_aerosol_mixing_ratios_and_requires_fast(monkeypatch):
    # Regression test for P0 dead monkey-patch + P1 #9 fast=False & strict refusal:
    # attach_fast_merra2 must refuse strict numerics and fast=False, and bind aerosol_mixing_ratios on fast=True.
    from woof import numerics as _num

    class _FakeArray:
        def astype(self, _dt):
            return self

    fake_cp = types.SimpleNamespace(float32="f32")
    monkeypatch.setitem(__import__("sys").modules, "cupy", fake_cp)

    fake_inp = types.SimpleNamespace(
        fast=True,
        lon=_FakeArray(),
        sinlat=_FakeArray(),
        coslat=_FakeArray(),
        aerosol_mixing_ratios=lambda *a, **kw: "OLD",
    )
    monkeypatch.setattr(_num, "mode", lambda: "strict")
    with pytest.raises(ValueError, match="strict"):
        grf.attach_fast_merra2(fake_inp)

    monkeypatch.setattr(_num, "mode", lambda: "fast")
    fake_inp_off = types.SimpleNamespace(
        fast=False,
        lon=_FakeArray(),
        sinlat=_FakeArray(),
        coslat=_FakeArray(),
        aerosol_mixing_ratios=lambda *a, **kw: "OLD",
    )
    with pytest.raises(ValueError, match="fast=True"):
        grf.attach_fast_merra2(fake_inp_off)

    grf.attach_fast_merra2(fake_inp)
    assert fake_inp.aerosol_mixing_ratios.__name__ == "_merra2_interpolate_fast"
    assert fake_inp.merra2_interpolate == fake_inp.aerosol_mixing_ratios


def _parse_cu_struct_fields(src: str, struct_name: str) -> list[str]:
    m = re.search(rf"struct\s+{struct_name}\s*\{{(.*?)\}};", src, re.S)
    assert m is not None, f"struct {struct_name} not found in {_FAST_CU}"
    body = re.sub(r"//.*", "", m.group(1))
    fields: list[str] = []
    for stmt in body.split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        # Remove leading type tokens before the first identifier list
        parts = [p.strip() for p in stmt.split(",")]
        for idx, p in enumerate(parts):
            tok = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", p)
            assert tok, f"cannot parse field in {struct_name}: {p!r}"
            fields.append(tok[-1])
    return fields


@pytest.mark.parametrize(
    "cu_name,py_cls",
    [
        ("PrepConstV2", grf._PrepConstV2),
        ("PoolRadScratchV2", grf._PoolRadScratchV2),
        ("PoolRadDescV2", grf._PoolRadDescV2),
        ("DcycPoolDescV2", grf._DcycPoolDescV2),
    ],
)
def test_v2_ctypes_structs_match_cuda_header_1to1(cu_name, py_cls):
    src = _FAST_CU.read_text(encoding="utf-8")
    cu_fields = _parse_cu_struct_fields(src, cu_name)
    py_fields = [name for name, _ in py_cls._fields_]
    assert py_fields == cu_fields, f"{cu_name} field mismatch:\n  py={py_fields}\n  cu={cu_fields}"


def test_v2_cuda_source_has_no_double_types_or_bad_fdlibm_names():
    src = _FAST_CU.read_text(encoding="utf-8")
    code = re.sub(r"//.*", "", src)
    assert not re.search(r"\bdouble\b", code), "double type found in gfs_rrtmgp_fast.cu"
    # Verify all v2 kernels exist
    for sym in (
        "gfs_rad_prep_v2",
        "gfs_merra2_bracket_v2",
        "gfs_merra2_gocart_fused_v2",
        "gfs_rad_mask_v2",
        "gfs_rad_lw_v2",
        "gfs_rad_sw_v2",
        "gfs_rad_post_v2",
        "gfs_dcyc2t3_pool_v2",
        "gfs_coszmn_v2",
    ):
        assert f"void {sym}(" in code, f"missing kernel {sym}"

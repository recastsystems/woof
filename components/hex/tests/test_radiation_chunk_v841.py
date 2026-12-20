"""Radiation chunk width: priced by the engine, never on small cards."""

import pytest

from woof.hex import radiation_chunk_v841 as rc

GIB = 2**30


def _price(width):
    # Affine like legacy_radiation_vram_bytes: constants + per-column workspace.
    return 300 * 2**20 + width * 900_000


def test_large_card_widens_within_budget_on_quantum():
    width = rc.choose_width(ncol=327_680, nz=55, p_top=3000.0, total_bytes=96 * GIB,
                            price=_price, default_bytes=_price(2304))
    assert width is not None and width % rc.QUANTUM == 0
    assert width > 2816
    assert _price(width) <= rc.RADIATION_CHUNK_BUDGET_FRACTION * 96 * GIB
    assert _price(width + rc.QUANTUM) > rc.RADIATION_CHUNK_BUDGET_FRACTION * 96 * GIB


def test_small_card_keeps_engine_width():
    assert rc.choose_width(ncol=327_680, nz=55, p_top=3000.0, total_bytes=32 * GIB,
                           price=_price, default_bytes=_price(2048)) is None


def test_width_never_exceeds_the_rank_columns():
    width = rc.choose_width(ncol=1000, nz=55, p_top=3000.0, total_bytes=96 * GIB,
                            price=_price, default_bytes=_price(256))
    assert width == 1024


def test_default_over_budget_keeps_engine_width():
    assert rc.choose_width(ncol=327_680, nz=55, p_top=3000.0, total_bytes=96 * GIB,
                           price=_price, default_bytes=10**12) is None


class RRTMGLegacyRadiation:
    def __init__(self):
        self.column_chunk = None
        self.p_top = 3000.0


class _Seam:
    def __init__(self, adapter):
        self._driver = type("D", (), {"radiation_callable": adapter})()
        self._identity = {"n_columns": 327_680, "n_levels": 55, "p_top_pa": 3000.0}


def test_engine_setting_and_explicit_width(monkeypatch):
    adapter = RRTMGLegacyRadiation()
    monkeypatch.setenv("WOOF_HEX_RADIATION_CHUNK", "engine")
    receipt = rc.widen_radiation_chunk(_Seam(adapter), cp=None)
    assert adapter.column_chunk is None and receipt["applied"] is False
    monkeypatch.setenv("WOOF_HEX_RADIATION_CHUNK", "4096")
    receipt = rc.widen_radiation_chunk(_Seam(adapter), cp=None)
    assert adapter.column_chunk == 4096 and receipt["applied"] is True
    monkeypatch.setenv("WOOF_HEX_RADIATION_CHUNK", "zero")
    with pytest.raises(ValueError, match="ambiguous radiation receipt"):
        rc.widen_radiation_chunk(_Seam(RRTMGLegacyRadiation()), cp=None)


def test_other_radiation_schemes_are_untouched(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_RADIATION_CHUNK", raising=False)
    other = type("GsfcSwRadiation", (), {"column_chunk": None})()
    receipt = rc.widen_radiation_chunk(_Seam(other), cp=None)
    assert other.column_chunk is None and receipt["applied"] is False


def _rrtmgp(chunk=3125):
    return type("RRTMGPRadiation", (), {"column_chunk": chunk, "chunk_workspace": None,
                                        "longwave": True, "shortwave": True})()


def test_rrtmgp_engine_setting_keeps_the_engine_width(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_RRTMGP_CHUNK", "engine")
    adapter = _rrtmgp()
    receipt = rc.widen_radiation_chunk(_Seam(adapter), cp=None)
    assert adapter.column_chunk == 3125 and receipt["applied"] is False


def test_rrtmgp_forced_width_stays_under_the_32_bit_index_ceiling(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_RRTMGP_CHUNK", "1000000")
    adapter = _rrtmgp()
    receipt = rc.widen_radiation_chunk(_Seam(adapter), cp=None)
    assert receipt["applied"] is True and adapter.column_chunk == receipt["width"]
    from woof.core.rrtmgp import RRTMGP_INDEX_LIMIT, rrtmgp_above_model_layer_counts
    nlay = 55 + max(rrtmgp_above_model_layer_counts(3000.0))
    assert adapter.column_chunk % rc.QUANTUM == 0
    assert adapter.column_chunk * (nlay + 1) * 256 < RRTMGP_INDEX_LIMIT


def test_rrtmgp_small_card_keeps_the_engine_width(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.delenv("WOOF_HEX_RRTMGP_CHUNK", raising=False)
    monkeypatch.delenv("CARD_QUEUE_MODE", raising=False)
    cp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(mem_info=(0, 32 * GIB))))
    adapter = _rrtmgp()
    receipt = rc.widen_radiation_chunk(_Seam(adapter), cp=cp)
    assert adapter.column_chunk == 3125 and receipt["applied"] is False


@pytest.mark.parametrize("mode,budget,expected", [
    ("pool", "9000", 9000 * 2**20), ("pool", "200000", 96 * GIB),
    ("exclusive", "9000", 96 * GIB), ("pool", "0", 96 * GIB),
])
def test_widening_uses_pool_reservation(monkeypatch, mode, budget, expected):
    monkeypatch.setenv("CARD_QUEUE_MODE", mode)
    monkeypatch.setenv("CARD_QUEUE_VRAM_MIB", budget)
    assert rc.chunk_capacity(96 * GIB) == expected


def test_small_pool_share_keeps_engine_width_on_large_card(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setenv("CARD_QUEUE_MODE", "pool")
    monkeypatch.setenv("CARD_QUEUE_VRAM_MIB", "9000")
    monkeypatch.setenv("WOOF_HEX_RADIATION_CHUNK", "auto")
    monkeypatch.setitem(sys.modules, "woof.core.rrtmg_legacy", SimpleNamespace(
        legacy_radiation_vram_bytes=lambda **kwargs: _price(kwargs.get("column_chunk", 2816))))
    cp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(mem_info=(90 * GIB, 96 * GIB))))
    adapter = RRTMGLegacyRadiation()
    result = rc.widen_radiation_chunk(_Seam(adapter), cp=cp)
    assert result["applied"] is False and adapter.column_chunk is None
    assert result["chunk_capacity_bytes"] == 9000 * 2**20


class _SeamL127:
    def __init__(self, adapter, ncol=655_362):
        self._driver = type("D", (), {"radiation_callable": adapter})()
        self._identity = {"n_columns": ncol, "n_levels": 127, "p_top_pa": 100.0}


def _card(total_bytes):
    from types import SimpleNamespace
    return SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(mem_info=(total_bytes, total_bytes))))


def _rrtmgp_ceiling(levels, p_top):
    from woof.core.rrtmgp import RRTMGP_INDEX_LIMIT, rrtmgp_above_model_layer_counts
    nlay = levels + max(rrtmgp_above_model_layer_counts(p_top))
    return nlay, RRTMGP_INDEX_LIMIT


@pytest.mark.parametrize("card_gib", [96, 180])
def test_rrtmgp_auto_is_the_default_and_widens_on_large_cards(monkeypatch, card_gib):
    """Default ``auto``: a 96 GB or 180 GB card widens RRTMGP past the engine's 3,125 columns
    (the B200 case runs past 32,768), on the quantum, inside the budget and the 32-bit index ceiling."""
    monkeypatch.delenv("WOOF_HEX_RRTMGP_CHUNK", raising=False)
    monkeypatch.delenv("CARD_QUEUE_MODE", raising=False)
    adapter = _rrtmgp()
    receipt = rc.widen_radiation_chunk(_SeamL127(adapter), cp=_card(card_gib * GIB))
    nlay, limit = _rrtmgp_ceiling(127, 100.0)
    width = adapter.column_chunk
    assert receipt["applied"] is True and receipt["setting"] == "auto" and receipt["width"] == width
    assert width > 3125 and width % rc.QUANTUM == 0
    assert width * (nlay + 1) * 256 < limit
    budget = rc.RADIATION_CHUNK_BUDGET_FRACTION * card_gib * GIB
    assert receipt["estimated_transient_bytes"] <= budget
    if card_gib == 180:
        assert width > 32_768


def test_rrtmgp_auto_never_passes_the_rank_columns(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_RRTMGP_CHUNK", raising=False)
    monkeypatch.delenv("CARD_QUEUE_MODE", raising=False)
    adapter = _rrtmgp()
    rc.widen_radiation_chunk(_SeamL127(adapter, ncol=40_962), cp=_card(180 * GIB))
    assert 3125 < adapter.column_chunk <= 40_962 + rc.QUANTUM


def test_rrtmgp_keeps_a_preallocated_workspace_width(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_RRTMGP_CHUNK", "32768")
    adapter = _rrtmgp()
    adapter.chunk_workspace = object()
    receipt = rc.widen_radiation_chunk(_SeamL127(adapter), cp=_card(180 * GIB))
    assert adapter.column_chunk == 3125 and receipt["applied"] is False


def test_the_backend_receipt_names_the_chunk_width_its_seam_runs():
    """Before 0.7.8 the width was only printed by the seam, which the forecast door drops: no run record named it."""
    from unittest.mock import MagicMock

    from woof.hex import cuda_arwen_physics_v841 as arwen

    backend = MagicMock()
    backend._engine.manifest = {}
    backend._constructor.receipt.return_value = {}
    backend.radiation_chunk_receipt = {"applied": True, "width": 32768}
    named = arwen.PersistentTwoPhaseCudaPhysicsBackendV841._base_receipt(backend)["radiation_chunk"]
    assert named == {"applied": True, "width": 32768}
    del backend.radiation_chunk_receipt  # a backend that sized no chunk says nothing rather than stopping
    assert arwen.PersistentTwoPhaseCudaPhysicsBackendV841._base_receipt(backend)["radiation_chunk"] == {}

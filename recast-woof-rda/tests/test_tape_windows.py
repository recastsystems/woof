"""Tape windows (tuned_compiled_model.plan_tape_windows): the planned windows cover every operation once, in order, and
each stays within its target unless one operation alone is larger; at most TAPE_WINDOWS_MAX windows."""
import pytest

T = pytest.importorskip("woof_rda.engines.fourdvar.tuned_compiled_model")


def _check(op_bytes, target):
    w = T.plan_tape_windows(op_bytes, target)
    assert w[0][0] == 0 and w[-1][1] >= len(op_bytes)
    for (a, b), (c, _) in zip(w, w[1:]):
        assert b == c and a < b
    assert len(w) <= T.TAPE_WINDOWS_MAX
    return w


def test_a_tape_that_fits_is_one_window():
    assert _check([1, 2, 3], 6) == [(0, T._ALL_OPS)]


def test_windows_stay_within_the_target():
    ops = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
    w = _check(ops, 10)
    for a, b in w:
        part = ops[a:min(b, len(ops))]
        assert sum(part) <= 10 or len(part) == 1


def test_no_more_than_the_most_windows():
    w = _check([10] * 100, 1)
    assert len(w) <= T.TAPE_WINDOWS_MAX


def test_windows_are_packed_from_the_end_when_asked(monkeypatch):
    # every run but the last stops where its window ends: a full last window leaves the least to rerun
    monkeypatch.setenv("WOOF_RDA_TAPE_WINDOWS_EVEN", "0")
    w = _check([1] * 90, 40)
    assert [min(b, 90) - a for a, b in w] == [10, 40, 40]


def test_windows_are_even_by_default(monkeypatch):
    # packed from the end, the last window kept no room to spare: on a 96 GB card at --max-vram-gib 27.8 snapshots
    # went to host memory and the plan grew from 2 windows to 4
    monkeypatch.delenv("WOOF_RDA_TAPE_WINDOWS_EVEN", raising=False)
    w = _check([1] * 90, 40)
    assert len(w) == 3
    assert [min(b, 90) - a for a, b in w] == [30, 30, 30]


def test_as_few_windows_as_the_target_allows(monkeypatch):
    ops = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
    monkeypatch.setenv("WOOF_RDA_TAPE_WINDOWS_EVEN", "0")
    assert len(_check(ops, 15)) == len(T._greedy_tape_windows(ops, 15))
    monkeypatch.delenv("WOOF_RDA_TAPE_WINDOWS_EVEN")
    assert len(_check(ops, 15)) == len(T._greedy_tape_windows(ops, 15))
    assert T.tape_window_bytes_max(ops, _check(ops, 15)) <= T.tape_window_bytes_max(ops, T._greedy_tape_windows(ops, 15))


def test_every_recipe_names_the_words_its_outputs_hold():
    """A launch kept as its recipe writes each output it gives back whole: the sizes it is checked against exist for
    every output so given (an output without them is never recomputed, so the tape would keep its copy unnoticed)."""
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    E = D.PrunedSnapshotHbmAdjointEngine
    sizes = D._IntArgs(list(range(2, 40)))
    for kname, (outs, inout, scratch) in E.RECOMPUTE.items():
        assert not set(outs) & set(inout) and not (set(outs) | set(inout)) & set(scratch), kname
        if outs:
            assert set(E.RECOMPUTE_WORDS[kname](sizes)) >= set(outs), kname


def test_snapshot_cache_forgets_twins_with_the_words():
    H = pytest.importorskip("woof_rda.engines.fourdvar.hbm_adjoint_engine")
    c = H._SnapCache()
    c[1] = "a"
    c[2] = "b"
    c.twin(1, 3)
    assert 3 in c.twins.get(1, set()) and 1 in c.twins.get(3, set())
    c.pop(1)
    assert 1 not in c.twins and all(1 not in v for v in c.twins.values())
    c.twin(2, 4)
    c.clear()
    assert not c and not c.twins


def _tape_env_default(monkeypatch):
    for name in ("WOOF_RDA_DYN_EXACT", "WOOF_RDA_TAPE_DEDUP", "WOOF_RDA_TAPE_RECOMPUTE",
                 "WOOF_RDA_TAPE_RECOMPUTE_ACOUSTIC_RU_V841", "WOOF_RDA_TAPE_RECOMPUTE_ACOUSTIC_RS_TS_CHUNK_V841"):
        monkeypatch.delenv(name, raising=False)


def test_the_tape_as_stored_copies_every_word(monkeypatch):
    H = pytest.importorskip("woof_rda.engines.fourdvar.hbm_adjoint_engine")
    _tape_env_default(monkeypatch)
    assert H.tape_dedup_on() and H.tape_recompute_on()
    with H.tape_as_stored():
        assert not H.tape_dedup_on() and not H.tape_recompute_on()
    assert H.tape_dedup_on() and H.tape_recompute_on()


def test_the_fused_column_needs_the_tape_as_stored_to_fit_one_window():
    one = [(0, T._ALL_OPS)]
    assert not T.tape_fits_as_stored({"windows": one, "bytes": [1, 2], "target": 10, "stored": 20})
    assert T.tape_fits_as_stored({"windows": one, "bytes": [1, 2], "target": 10, "stored": 10})
    assert T.tape_fits_as_stored({"windows": one, "bytes": [1, 2], "target": 10})
    assert not T.tape_fits_as_stored({"windows": [(0, 1), (1, T._ALL_OPS)], "bytes": [1, 2], "target": 10,
                                      "stored": 3})


def test_the_momentum_recipes_are_used_when_asked_for(monkeypatch):
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    E = D.PrunedSnapshotHbmAdjointEngine
    _tape_env_default(monkeypatch)
    assert E.RECOMPUTE_OPT_IN <= set(E.RECOMPUTE)
    assert not E._recipe_switch(E, "acoustic_ru_v841")
    assert E._recipe_switch(E, "acoustic_rs_ts_chunk_v841")
    monkeypatch.setenv("WOOF_RDA_TAPE_RECOMPUTE_ACOUSTIC_RU_V841", "1")
    assert E._recipe_switch(E, "acoustic_ru_v841")
    monkeypatch.setenv("WOOF_RDA_TAPE_RECOMPUTE_ACOUSTIC_RS_TS_CHUNK_V841", "0")
    assert not E._recipe_switch(E, "acoustic_rs_ts_chunk_v841")


def test_the_column_rw_p_recipe_is_used_when_asked_for(monkeypatch):
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    E = D.PrunedSnapshotHbmAdjointEngine
    _tape_env_default(monkeypatch)
    assert not E._recipe_switch(E, "acoustic_column_pre_v841")
    monkeypatch.setenv("WOOF_RDA_TAPE_RECOMPUTE_ACOUSTIC_COLUMN_PRE_V841", "1")
    assert E._recipe_switch(E, "acoustic_column_pre_v841")


def test_the_column_reverse_is_one_launch_only_on_buffers_of_their_own():
    import types
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    E = D.PrunedSnapshotHbmAdjointEngine
    tok = lambda b: types.SimpleNamespace(bid=b)
    n = iter(range(1000))
    recs = {op: {"toks": {}} for op in ("pre", "sw", "pw", "rt")}
    for op, ai, _bit, _rows in E.CHAIN_GRADS:
        recs[op]["toks"][ai] = tok(next(n))
    assert E._chain_col_ok(E, recs["pre"], recs["sw"], recs["pw"], recs["rt"]["toks"])
    recs["pw"]["toks"][9] = tok(recs["pw"]["toks"][10].bid)        # rw and rw_save one buffer
    assert not E._chain_col_ok(E, recs["pre"], recs["sw"], recs["pw"], recs["rt"]["toks"])
    recs["pw"]["toks"][9] = tok(next(n))
    del recs["sw"]["toks"][4]                                          # a gradient without its buffer
    assert not E._chain_col_ok(E, recs["pre"], recs["sw"], recs["pw"], recs["rt"]["toks"])

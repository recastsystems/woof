"""HAILCAST with one stone a thread and its level remembered (GPUWM_HEX_HAILCAST_ONE_STONE): the words of the ordinary
launch and of the Fortran, on the 94 storm columns of tests/data/oracles/hailcast."""
from pathlib import Path

import numpy as np
import pytest

from woof.hex import hail_stones_v842 as stones

ORACLE = Path(__file__).parent / "data/oracles/hailcast/real_columns.npz"
MODEL = """struct {name} {{
__device__ void interp(const HailArray<float>& aa,float& a,float& p,int& ifout,const HailArray<float>& pa,int& itel) {{
ifout = 1;
for(i=1; i<=(itel-1) && ifout==1; i+=1) {{
if(((p<=pa(i))&&(p>pa((i+1))))) {{
a = aa(i);
ifout = 0;
}} }} }} }};
"""


def test_the_search_of_both_models_begins_where_the_last_one_ended():
    text = stones.remembering(MODEL.format(name="A") + MODEL.format(name="B"))
    assert text.count("int seek(float p") == 2 and text.count("for(i=seek(p,pa,itel);") == 2
    assert text.count("ifout = 0; held = i;") == 2 and "for(i=1;" not in text
    assert stones.remembering(text) == text          # an engine whose own text begins there is left as it is
    with pytest.raises(RuntimeError, match="2 expected"):
        stones.remembering(MODEL.format(name="A"))


def test_the_installed_engine_s_stones_are_taken(monkeypatch):
    """gpuwm 3.1.0 took the search over, and the switch then said "not taken" and ran the ordinary launch."""
    pytest.importorskip("woof.core.hail_fast")
    monkeypatch.setenv(stones.SWITCH, "1")
    assert stones.taken("workspace")


def test_the_remembered_level_is_the_searched_one():
    pa = np.sort(np.random.default_rng(3).uniform(5e3, 1e5, 50).astype(np.float32))[::-1]
    walk = np.cumsum(np.random.default_rng(4).normal(0, 900, 4000)) + 5e4
    held = 1

    def search(p, start):
        return next((i for i in range(start, 50) if p <= pa[i - 1] and p > pa[i]), None)

    for p in np.clip(walk, 1e3, 1.1e5).astype(np.float32):
        near = next((i for i in (held, held + 1, held - 1) if 1 <= i < 50 and p <= pa[i - 1] and p > pa[i]), 1)
        level = search(p, near)
        assert level == search(p, 1)
        held = level or held


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(stones.SWITCH, raising=False)
    assert not stones.taken("workspace")
    monkeypatch.setenv(stones.SWITCH, "1")
    assert not stones.taken("frame")


def test_the_launch_is_taken_with_the_text_the_installed_engine_has(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (hex 0.8.0 with gpuwm 3.1.0): the engine began to remember the level itself, this
    module's rewrite of the same lines found another form, and the switch was asked for and not taken."""
    pytest.importorskip("woof.core.hail_fast", exc_type=ImportError)
    monkeypatch.setenv(stones.SWITCH, "1")
    assert stones.taken("workspace")


@pytest.mark.gpu
@pytest.mark.parametrize("version", ["wrf_39_noaa", "wrf_461"])
@pytest.mark.parametrize("columns", [94, 500])
def test_the_same_words_as_the_ordinary_launch_and_the_fortran(version, columns):
    cp = pytest.importorskip("cupy")
    hail = pytest.importorskip("woof.core.hail")
    pytest.importorskip("woof.core.hail_fast")
    data = np.load(ORACLE)
    pick = np.arange(columns) % 94
    nz = data["profiles"].shape[2]
    profiles = tuple(cp.asarray(np.ascontiguousarray(data["profiles"][v][pick].T)) for v in range(11))
    ht, dur = cp.asarray(data["ht"][pick]), cp.asarray(np.where(np.arange(columns) % 7 == 3, 600.0, data["wdur"][pick]).astype("f4"))
    words = []
    for one in (False, True):
        out = tuple(cp.zeros(columns, cp.float32) for _ in range(9))
        if one:
            stones.launch(cp, version, profiles, ht, dur, out, columns, nz, hail.workspace_shape)
        else:
            hail.launch_hailcast(version, profiles, ht, dur, out, columns, 1, nz,
                                 cp.zeros(hail.workspace_shape(nz, columns), cp.float32))
        words.append(cp.asnumpy(cp.stack(out)))
    assert np.array_equal(words[0].view(np.uint32), words[1].view(np.uint32))
    lasted = np.arange(columns) % 7 != 3
    assert np.abs(words[1][:5].T - data[version][pick])[lasted].max() < 0.01 and not words[1][:, ~lasted].any()

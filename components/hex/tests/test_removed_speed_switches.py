"""Speed switches that could not change a run are gone (0.7.16), so no option is offered that does nothing.

THE GAP THIS CLOSES: ``GPUWM_HEX_FUSED_DAMP_RU_MULTI=1`` was offered as the fused divergence damping and acoustic
momentum pair on several cards, and could never take effect: the pair is admitted only where the acoustic state holds
its own damping reference, which is a run without a halo exchanger, that is one card. A 60 km ``gfs_v17`` globe on two
cards (GFS 2026-12-08 12Z, 6 h) wrote the same bytes in all 474,157,392 stored values with the switch as without it.

``GPUWM_HEX_GLOBAL_ACOUSTIC_FUSION=1`` fused the acoustic preparation, the rs/ts update and the column solve of
``advance_acoustic_step_cuda_v841``. A fast-mode run, the default of every suite since 0.7.15, takes the fast acoustic
stage (``advance_acoustic_stage_fast_v841``, its own fused column) and never calls that step, so the switch could act
only in strict numerics, whose kernels stay the reference. Its kernel text is kept, launched by nothing, so the strict
module's source and its digests do not move.

``GPUWM_HEX_MYNN_HRRRV5_COLUMNS=1`` swapped MYNN-EDMF's four-lane column kernel for one with the hrrrv5 options folded
in. A fast-mode run computes MYNN in the fused binary32 column (``mynn_fast_v611.run_fast``) and returns before the lane
kernels are chosen, so the switch could act only outside fast mode; on a 3 km hrrrv5 region (HRRR 2024-05-21 12Z,
1 h) it changed none of 60,726,979 stored values and no step time.

``GPUWM_HEX_INLINE_SCRUB=1`` swapped regional host paths (batched column scrubs, per-stream check waits, a second call
record writer, boundary columns by index) for the fast mode's own. On the same region it changed none of the stored
values and made every paired run slower: 0.079, 0.071 and 0.081 s a step against 0.047, 0.053 and 0.071 s plain.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from woof.hex import turbo_controls as tc

SRC = Path(tc.__file__).resolve().parent
DOCS = Path(__file__).resolve().parents[1] / "docs"

#: switch word -> the turbo_controls reader it had
REMOVED = {
    "GPUWM_HEX_FUSED_DAMP_RU_MULTI": "fused_damp_ru_multi_enabled",
    "GPUWM_HEX_GLOBAL_ACOUSTIC_FUSION": "global_acoustic_fusion_enabled",
    "GPUWM_HEX_MYNN_HRRRV5_COLUMNS": "mynn_hrrrv5_columns_enabled",
    "GPUWM_HEX_INLINE_SCRUB": "inline_scrub_enabled",
}


@pytest.mark.parametrize("word", sorted(REMOVED))
def test_no_source_or_page_reads_a_removed_switch(word):
    readers = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if word in p.read_text(encoding="utf-8")]
    assert readers == [], f"{word} is still read by {readers}"
    pages = [p.name for p in DOCS.glob("*.md") if f"`{word}`" in p.read_text(encoding="utf-8")]
    assert pages == [], f"{word} is still offered on {pages}"
    assert not hasattr(tc, REMOVED[word])
    assert word not in {row[0] for row in tc.OUTSIDE_FRONT_DOOR}

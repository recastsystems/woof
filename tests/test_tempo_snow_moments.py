"""TEMPO's snow moments in fast numerics: the mass moment is the second moment (NCAR/TEMPO ace0eae).

TEMPO v3.0.3 to v3.2.5 take the two branches of snow_moments the wrong way round, so with bm_s = 2 every snow
moment is built on a fitted second moment.  Fast numerics runs them the right way round, always together with the
rain-snow table built for them; strict numerics keeps the released text and table.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from woof import tempo_assets as ta
from woof.core.thompson_contract import TableAsset

HEADERS = Path(ta.__file__).parent / "core/kernels/tempo325"


def _second_moment(source: str, function: str) -> str:
    """The body of ``function`` from its bm_s test to the end of that if/else."""
    body = source.split(function, 1)[1]
    body = body[body.index("if (bm_s > 2.0"):]
    return re.sub(r"\s+", " ", body[:body.index("if (smo2)")])


def test_every_fast_column_takes_the_mass_moment_and_strict_keeps_the_released_text():
    from woof.core import tempo_fast, tempo_gfs_fast, tempo_mixed

    sources = {
        "fast": (tempo_fast.kernel_source, "snow_moments(const TempoParams"),
        "mixed": (tempo_mixed.kernel_source, "snow_moments(const TempoParams"),
        "gfs": (tempo_gfs_fast.gfs_fast_source, "void gfs_snow_moments("),
    }
    for name, (make, function) in sources.items():
        fixed = _second_moment(make(HEADERS, "mass"), function)
        released = _second_moment(make(HEADERS), function)
        first, other = fixed.split("} else {", 1)
        assert re.search(r"smo2_ = (\*smob|sb_val);", first) and "tempo_pow" not in first, name
        assert "tempo_pow" in other, name
        assert "tempo_pow" in released.split("} else {", 1)[0], name
    # the header itself is the strict reference and does not move
    assert "smo2_ = tempo_pow((*smob / a_), (1.0 / b_));\n  } else {\n    smo2_ = *smob;" in \
        (HEADERS / "tempo_common.cuh").read_text(encoding="utf-8")


def _tables(tmp_path, monkeypatch):
    root, source = tmp_path / "root", tmp_path / "source" / ta.TEMPO_SNOW_MOMENTS_DIR
    root.mkdir(); source.mkdir(parents=True)
    rows = {a.filename: a.filename.encode() * 3 for a in ta.TEMPO_TABLE_ASSETS}
    for name, data in rows.items():
        (root / name).write_bytes(data)
    assets = tuple(TableAsset(n, len(d), hashlib.sha256(d).hexdigest()) for n, d in rows.items())
    new = b"corrected" * 5
    (source / "qr_acr_qs_data_tempo_v3").write_bytes(new)
    monkeypatch.setattr(ta, "TEMPO_TABLE_ASSETS", assets)
    monkeypatch.setattr(ta, "TEMPO_SNOW_MOMENTS_ASSET",
                        TableAsset("qr_acr_qs_data_tempo_v3", len(new), hashlib.sha256(new).hexdigest()))
    monkeypatch.setattr(ta, "_CORRECTED", {})
    monkeypatch.setenv(ta.TEMPO_TABLE_ROOT_ENV, str(root))
    monkeypatch.setenv(ta.TEMPO_TABLE_SOURCE_ROOT_ENV, str(source.parent))
    monkeypatch.delenv(ta.TEMPO_SNOW_MOMENTS_ENV, raising=False)
    return root, new, rows


def test_the_corrected_table_is_staged_beside_the_other_three(tmp_path, monkeypatch):
    root, new, rows = _tables(tmp_path, monkeypatch)
    folder = ta.corrected_snow_tables(root)
    assert folder == root / ta.TEMPO_SNOW_MOMENTS_DIR
    assert (folder / "qr_acr_qs_data_tempo_v3").read_bytes() == new
    for name, data in rows.items():
        assert (root / name).read_bytes() == data          # the released set stays for strict numerics
        if name != "qr_acr_qs_data_tempo_v3":
            assert (folder / name).read_bytes() == data
    assert ta.corrected_snow_tables(root) == folder
    monkeypatch.setenv(ta.TEMPO_SNOW_MOMENTS_ENV, "upstream")
    assert ta.corrected_snow_tables(root) is None


def test_without_the_table_a_run_keeps_the_released_pair_and_says_so(tmp_path, monkeypatch, capsys):
    root, _new, _rows = _tables(tmp_path, monkeypatch)
    monkeypatch.delenv(ta.TEMPO_TABLE_SOURCE_ROOT_ENV)

    def no_network(*_a, **_k):
        raise ta.TableAssetError("no route")

    monkeypatch.setattr(ta, "fetch_asset_from_url", no_network)
    assert ta.corrected_snow_tables(root) is None
    said = capsys.readouterr().err
    assert "keeps TEMPO v3.2.5" in said and "no route" in said
    assert ta.corrected_snow_tables(root) is None
    assert "keeps TEMPO" not in capsys.readouterr().err    # said once


_PAIR = r"""
import json
import cupy as cp
import numpy as np
from woof import numerics, tempo_assets as ta
from woof.core import tempo_runtime as tr
root = ta.ensure_tempo_tables()
kw = dict(table_dir=root, nz_max=50, version="v3.2.5", hailaware=False, max_work_bytes=1 << 28)
new, old = tr.TempoRuntime(**kw), tr.TempoRuntime(**kw, snow_moments="upstream")
a, b, o, moved = cp.asnumpy(new.blob), cp.asnumpy(old.blob), 0, []
for name, count in new.layout:
    if not np.array_equal(a[o:o + count], b[o:o + count], equal_nan=True):
        moved.append(name)
    o += count
print(json.dumps({"mode": numerics.mode(), "pair": [new.snow_moments, old.snow_moments], "moved": moved}))
"""


@pytest.mark.gpu
def test_the_runtime_pairs_the_moments_with_their_table():
    """In fast numerics (a process of its own: the battery runs strict) the runtime takes the corrected
    moments with their table, and the table moves only the rain-snow collection records."""
    pytest.importorskip("cupy")
    import json
    import os
    import subprocess
    import sys

    env = dict(os.environ, GPUWM_NUMERICS="fast")
    env.pop(ta.TEMPO_SNOW_MOMENTS_ENV, None)
    done = subprocess.run([sys.executable, "-c", _PAIR], env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["mode"] == "fast" and got["pair"] == ["mass", "upstream"], got
    assert got["moved"] and all("racs" in n or "sacr" in n for n in got["moved"]), got["moved"]

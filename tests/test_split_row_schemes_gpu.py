"""A cumulus column's answer does not depend on how wide its window's rows are.

WRF's New SAS (cu_physics = 96) takes its three search limits over a whole
tile row, so a column's answer moves with the columns that share its row.  A
rank or a streamed tile holds only part of each row: with the limits taken
over the window's rows, a domain cut in x was not the one-card run.

* On the real 3 km, 49-level case an hour of the one-card run has the same
  words with either limits: there the row moved no column.  (The surface
  fields that differed between one card and two ranks of one card came from
  the shared WSM6 workspace, tests/test_shared_card_scratch_gpu.py.)
* WRF's own numbers for the size of it: the ``row`` columns of the oracle
  fixture share a row with a column of another surface pressure, the
  ``row-solo`` columns are the same inputs alone; at 60 levels the heating of
  one column differs by 49 K a day between the two.

The default now gives each column its own limits, WRF's ``row-solo`` words.
Strict numerics keeps the whole row of one WRF tile, and refuses a cut that
would split it.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")


def _rows(nz):
    from woof.verify import nsas_compare as N
    fx = N.load(nz)
    family = fx["hdr_i"][:, 3]
    row = np.nonzero(family == N.no.FAMILIES["row"])[0].reshape(-1, 2)
    solo = np.nonzero(family == N.no.FAMILIES["row-solo"])[0].reshape(-1, 2)
    return N, fx, row, solo


def _call(fx, members, nz):
    """The engine's cu_physics = 96 call on one j row of ``members``."""
    from woof.core.column_cumulus import ColumnCumulus
    hi, hf = fx["hdr_i"][members[0]], fx["hdr_f"][members[0]]
    nx = len(members)

    def level(name):
        a = fx[f"in.{name}"][members].T
        return cp.asarray(np.ascontiguousarray(a, dtype=np.float32)).reshape(-1, 1, nx)

    def plane(column):
        return cp.asarray(fx["hdr_f"][members, column].astype(np.float32)).reshape(1, nx)

    atmosphere = {"temperature": level("t"), "qv": level("qv"), "qc": level("qc"),
                  "qi": level("qi"), "pressure": level("p"), "exner": level("pi"),
                  "rho": level("rho"), "dz": level("dz8w"), "u": level("u"),
                  "v": level("v"), "p_interface": level("p8w")}
    fields = {"xland": plane(3), "pblh": plane(4), "hfx": plane(5), "qfx": plane(6)}
    state = SimpleNamespace(p=atmosphere["pressure"], w=level("w"),
                            qc=atmosphere["qc"], qi=atmosphere["qi"])
    cfg = SimpleNamespace(dx=float(hf[1]), dt=float(hf[0]), clock_dt=float(hf[0]),
                          mp_physics=int(hi[4]), sas_pgcon=float(hf[2]),
                          nsas_dx_factor=int(hi[5]), ra_lw_physics=0, ra_sw_physics=0)
    scheme = ColumnCumulus(96)
    scheme.bind_driver(SimpleNamespace(stepcu=int(hi[6])))
    out = scheme(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    return {name: cp.asnumpy(getattr(out, name)).reshape(-1, nx)
            for name in ("rthcuten", "rqvcuten", "rucuten", "rvcuten", "pratec")}


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("nz", (40, 60))
def test_nsas_column_keeps_its_answer_when_its_row_is_cut(nz, monkeypatch):
    from woof import numerics
    # the default's limits, in the battery's strict arithmetic: the words are WRF's
    monkeypatch.setattr(numerics, "strict_promised", lambda: False, raising=False)
    N, fx, row, solo = _rows(nz)
    moved = 0
    for pair, alone in zip(row, solo):
        whole = _call(fx, pair, nz)
        cut = [_call(fx, pair[k:k + 1], nz) for k in range(2)]
        for name, words in whole.items():
            joined = np.concatenate([part[name] for part in cut], axis=1)
            assert words.tobytes() == joined.tobytes(), (nz, tuple(pair), name)
            # and they are the words WRF gives the column on its own
            wrf = fx[f"out.driver.{name}"]
            np.testing.assert_array_equal(words, wrf[alone].T.reshape(words.shape), err_msg=name)
            moved += int((wrf[alone] != wrf[pair]).any())
    # The fixture tests something only where WRF's row does move a column.
    if nz == 60:
        assert moved > 0


def test_strict_refuses_a_cut_through_nsas_rows(monkeypatch):
    """Strict keeps WRF's row, so a cut in x is refused and a cut in y runs."""
    from woof import numerics
    from woof.config import RunConfig
    from woof.core.column_cumulus import split_row_refusal
    from woof.core.devices import DeviceOptions, DevicesRefused
    from woof.core.streaming import ranked_decision
    cfg = RunConfig(nx=150, ny=150, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0,
                    run_seconds=60.0, cu_physics=96, bl_pbl_physics=1)
    for strict in (True, False):
        monkeypatch.setattr(numerics, "strict_promised", lambda strict=strict: strict)
        assert (split_row_refusal(cfg, 87) is not None) is strict
        assert split_row_refusal(cfg, 150) is None
    monkeypatch.setattr(numerics, "strict_promised", lambda: True)
    with pytest.raises(DevicesRefused, match="whole 150-column row"):
        ranked_decision(cfg, DeviceOptions(count=2, ids=(0, 0), grid="1x2"))
    assert ranked_decision(cfg, DeviceOptions(count=2, ids=(0, 0), grid="2x1")).stream

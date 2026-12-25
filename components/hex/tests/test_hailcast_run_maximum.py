"""The largest hail of the run, beside each hour's (woof.hex.hailcast): the frames carry it and a resume keeps it."""

from __future__ import annotations

import threading
import types

import numpy as np

from woof.hex import hailcast


def _module(cells: int = 4) -> hailcast.Hailcast:
    """A Hailcast with host arrays in place of the card's: what fields, reset_window, carry and resume read."""
    module = hailcast.Hailcast.__new__(hailcast.Hailcast)
    host = types.SimpleNamespace(**{name: getattr(np, name) for name in ("maximum", "zeros", "asarray", "float32", "int32")},
                                 asnumpy=np.asarray)
    module.cp, module.n, module.n_out = host, cells, cells
    module.window = np.zeros((len(hailcast.HAILCAST_FIELDS), cells), np.float32)
    module.runmax = np.zeros(cells, np.float32)
    module.psd_window, module.psd_run = np.zeros((2, cells), np.float32), np.zeros((2, cells), np.float32)
    module.mask, module.dur = np.zeros(cells, np.int32), np.zeros(cells, np.float32)
    module.last, module.error, module.frames, module.resumed = 3600.0, None, 0, None
    module._join = lambda: None
    module._lock = threading.Lock()
    module.fail = lambda where, error: (_ for _ in ()).throw(error)
    return module


def test_the_run_maximum_outlives_the_hour():
    module = _module()
    module.psd_window[0] = [0.01, 0.03, 0.0, 0.0]
    module.runmax[:] = [10.0, 30.0, 0.0, 0.0]
    first = module.fields()
    np.testing.assert_array_equal(first["HAIL_MAXK1_RUN"][0], first["HAIL_MAXK1"][0])
    module.reset_window()
    module.psd_window[0] = [0.02, 0.0, 0.0, 0.0]
    second = module.fields()
    np.testing.assert_allclose(second["HAIL_MAXK1"][0], [0.02, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(second["HAIL_MAXK1_RUN"][0], [0.02, 0.03, 0.0, 0.0])
    np.testing.assert_allclose(second["HAILCAST_RUNMAX"][0], [10.0, 30.0, 0.0, 0.0])
    assert second["HAILCAST_RUNMAX"][2] == "mm" and second["HAIL_MAX2D_RUN"][2] == "m"
    assert {"HAILCAST_RUNMAX", "HAIL_MAXK1_RUN", "HAIL_MAX2D_RUN"} <= set(hailcast.LONG_NAMES)


def test_the_run_maximum_is_in_the_seal():
    module = _module()
    module.psd_window[1] = [0.05, 0.0, 0.0, 0.0]
    module.reset_window()
    sealed = module.carry()
    np.testing.assert_allclose(np.asarray(sealed[hailcast.CARRY + "psd_run"])[1], [0.05, 0.0, 0.0, 0.0])

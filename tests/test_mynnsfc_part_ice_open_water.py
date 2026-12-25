"""The open water of a cell with some ice gets the water routine's exchange in WRF 4.8.0's MYNN surface layer.

THE BREAKAGE THIS PREVENTS: the wrapper hands its open-water call the cell's ice cover, and the driver takes the ice routine
wherever there is some, so open water at -1.8 C under air at -15 C lost 4 to 5 % too much heat and 7 % too much vapour, with a
latent heat of a seventh.
"""
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import ruc_on_processor as processor
from woof.core import mynnsfc_b66187f as sfc
from woof.core import regional_speed

ICE = np.array([0.5, 0.03, 0.97, 0.0, 0.01, 1.0], np.float32)              # three part-ice cells, then none, too little, all
CFG = SimpleNamespace(sf_surface_physics=3, isfflx=1)


class Runner:
    """MynnSfcB66187f on a processor: the shipped text, its calls and its pointer order."""
    shape = ICE.shape

    def __init__(self, folder):
        header = (sfc._KDIR / "mynn_libm.cuh").read_text(encoding="utf-8")             # strict numerics' words, in a card's assembly
        source = processor.PRELUDE + sfc.module_source(fast_libm=True).replace(header, "")
        (folder / "s.cc").write_text(source, encoding="utf-8")
        subprocess.run(["c++", "-O1", "-ffp-contract=off", "-fno-strict-aliasing", "-shared", "-fPIC", "-w", folder / "s.cc", "-o",
                        folder / "s.so"], check=True)
        self.lib, self.absent, self.given = ctypes.CDLL(str(folder / "s.so")), np.zeros(ICE.size, np.float32), []
        self.lib.mynnsfc_wrf_tables(ctypes.byref(ctypes.c_int()))

    def call(self, fields, *, present, xice_threshold, cfg, itimestep, flag_lsm):
        self.given.append("xice" in fields)
        table = np.array([fields.get(name, self.absent).ctypes.data for name in sfc.FIELDS], np.uint64)
        errors = np.zeros(ICE.size, np.int32)
        for _ in range(20):
            for column in range(ICE.size):
                self.lib.set_column(column)
                self.lib.mynnsfc_wrf_columns(ctypes.c_void_p(table.ctypes.data), ctypes.c_void_p(errors.ctypes.data),
                                             ctypes.c_float(xice_threshold), ctypes.c_ulonglong(present), ICE.size, 0, 1, 0, 0, 1, 0,
                                             flag_lsm, 5)
        assert not errors.any() and not self.absent.any()


def cell(ice, **other):
    """Air at -15 C and 8 m/s over water at -1.8 C."""
    out = {name: np.zeros(ICE.size, np.float32) for name in sfc.FIELDS if name not in sfc.ABSENT}
    for name, value in dict(dict(u3d=8, u3d2=9, dz8w=18, dz8w2=24, t3d=258.15, th3d=258.15 * (1e5 / 101200) ** 0.2857, qv3d=8e-4,
                                 p3d=101200, rho3d=1.36, psfcpa=101325, tsk=271.4, znt=1e-4, ust=0.2, pblh=600, mavail=1, xland=2,
                                 xice=ice, qsfc=0.003, dx=3000), **other).items():
        out[name][:] = value
    return out


@pytest.mark.skipif(not shutil.which("c++"), reason="host C++ compiler unavailable")
def test_open_water_beside_ice_exchanges_as_open_water_does(tmp_path):
    runner, both = Runner(tmp_path), {}
    call = dict(present=sfc.WRF_SEA_PRESENT, xice_threshold=0.02, cfg=CFG, itimestep=5, flag_lsm=3)
    for name, ice in (("open sea", np.zeros_like(ICE)), ("with the cover", ICE)):
        both[name] = cell(ice)
        runner.call(both[name], **call)
    both["without"] = cell(ICE)
    runner.call({k: v for k, v in both["without"].items() if k != "xice"}, **call)
    part = slice(0, 3)
    for name in ("hfx", "qfx", "lh", "chs", "ust", "u10", "t2", "qsfc", "flhc"):
        np.testing.assert_array_equal(both["without"][name], both["open sea"][name], err_msg=name)
        np.testing.assert_array_equal(both["with the cover"][name][3:], both["open sea"][name][3:], err_msg=name)
    old, new = both["with the cover"], both["without"]
    assert (old["hfx"][part] > 1.03 * new["hfx"][part]).all() and (old["qfx"][part] > 1.05 * new["qfx"][part]).all()
    assert (old["lh"][part] < 0.2 * new["lh"][part]).all()


@pytest.mark.parametrize("mode, cover", [("fast", False), ("strict", True)])
def test_the_forecasts_second_call_is_the_waters_alone(monkeypatch, mode, cover):
    """run_wrf_surface_layer's two calls: the ice's has the cover, the open water's has it in strict numerics only."""
    given = []

    class Recorder:
        ch_land = xland_sea = mavail_sea = tsk_sea_in = cqs = dx = water_depth = np.zeros(ICE.size, np.float32)
        call = staticmethod(lambda fields, **_: given.append("xice" in fields))
        seaice_setup = seaice_blend = staticmethod(lambda *_, **__: None)

    monkeypatch.setitem(__import__("sys").modules, "cupy", np)
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: mode)
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    f = cell(ICE)
    f.update({f"{name}_sea": np.zeros(ICE.size, np.float32) for name in sfc.SEAICE_OWN})
    two = np.zeros((2, ICE.size), np.float32)
    air = dict.fromkeys(("u", "v", "temperature", "qv", "pressure", "dz", "theta", "rho", "p_interface"), two)
    sfc.run_wrf_surface_layer(f, air, CFG, itimestep=5, xice_threshold=0.02, tsk_local=f["tsk"], runner=Recorder, fractional=True,
                              seam_carriers=True)
    assert given == [True, cover]

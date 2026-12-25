"""RP15, LW1 and SW2: correct mode's RRTMG takes the year's carbon dioxide; exact mode keeps the drivers' 379 ppm."""
import datetime
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import gases_for_date
from woof.hex.mpasphys import radshared_v842
from woof.hex.mpasphys import rrtmg_lw_v842 as lw
from woof.hex.mpasphys import rrtmg_sw_v842 as sw
from woof.hex.mpasphys.rrfs import radiation_rrfs

#: NOAA GML's annual global means, ppm (https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_annmean_gl.txt).
NOAA = {2005: 378.98, 2016: 403.07, 2024: 422.79, 2025: 425.64}


def test_the_amount_is_noaas_for_the_year():
    for year, ppm in NOAA.items():
        assert gases_for_date.co2(year, ("RP15",)) == pytest.approx(ppm * 1e-6)
    assert gases_for_date.co2(2027, ("RP15",)) == pytest.approx(425.64e-6)  # the last year known is held
    assert gases_for_date.co2(2025) is None and gases_for_date.co2(2025, ("RP15",), "LW1") is None


@pytest.mark.parametrize("module,finding", [(lw, "RP15"), (radiation_rrfs, "LW1")], ids=["mpas", "rrfs"])
def test_the_longwave_slot_is_handed_it(module, finding, monkeypatch):
    monkeypatch.setattr(radiation_rrfs, "_ozone_pool", lambda *a: {})
    monkeypatch.setattr(radiation_rrfs, "angles_to_degrees", lambda radians, degrad: radians)
    monkeypatch.setattr(radshared_v842, "_from_public", lambda value, *a, **k: value)
    level = np.zeros((4, 2), np.float32)

    class Provider(dict):
        native = SimpleNamespace(get_table=lambda name: (np.array(
            {"julday": 280, "year": 2025}[name.rpartition(".")[2]]), ()))
        session = SimpleNamespace(layout=SimpleNamespace(dimensions={"nVertLevels": 3, "nCellsSolve": 2}))
        rrtmg_lw_tables = rrtmg_lw_rrfs_resources = None

        def prepared(self, name):
            return level

    provider = Provider(diag_physics={}, sfc_input={}, atm_input={}, tend_physics={}, constants={"degrad": 1.0},
                        mesh={"latCell": level[0], "indexToCellID": level[0]},
                        scalar_state={"has_reqc": 1, "has_reqi": 1, "has_reqs": 1})
    given = {}
    for mode in ((finding,), ()):
        call = SimpleNamespace(slot="radiation_lw", scheme="rrtmg_lw", corrections=frozenset(mode), options={})
        given[mode] = module.bind_native_pools(provider, call)["co2"]
    assert given[(finding,)] == pytest.approx(425.64e-6) and given[()] is None


def column():
    """The US standard atmosphere to 50 hPa in 40 layers, moist below: (model fields, interfaces, surface)."""
    pw = np.linspace(101325.0, 5000.0, 41)
    height = np.where(pw > 22632.0, 44330.8 * (1.0 - (pw / 101325.0) ** 0.190263), 11000.0 + 6341.6 * np.log(22632.0 / pw))
    kelvin = lambda z: np.maximum(288.15 - 0.0065 * z, 216.65)
    p, z = 0.5 * (pw[1:] + pw[:-1]), 0.5 * (height[1:] + height[:-1])
    nothing = np.zeros_like(p)
    model = dict(p3d=p, t3d=kelvin(z), dz8w=np.diff(height), pi3d=(p / 1e5) ** 0.2857,
                 qv3d=np.maximum(0.008 * np.exp(-z / 2200.0), 3e-6), qc3d=nothing, qi3d=nothing, qs3d=nothing,
                 cldfra3d=nothing, re_cloud=nothing + 1e-5, re_ice=nothing + 4e-5, re_snow=nothing + 1e-4)
    surface = dict(tsk=288.15, emiss=0.98, xland=1.0, xice=0.0, snow=0.0, xlat=40.0, xlong=0.0, albedo=0.2)
    return model, pw, kelvin(height), surface


@pytest.mark.gpu
def test_the_real_solvers_answer_it():
    cp = pytest.importorskip("cupy")
    from radiation_table_files import longwave as longwave_files, shortwave as shortwave_files
    longwave_pair, shortwave_pair = longwave_files(), shortwave_files()
    if not (longwave_pair and shortwave_pair):
        pytest.skip("the RRTMG tables of the physics resources are not on this machine")
    model, pw, tw, surface = column()
    row = lambda values: cp.asarray(np.asarray(values, np.float32)[None])
    tables = lw.load_tables_device(longwave_pair[0], decoder=longwave_pair[1])
    controls = dict(icloud=1, cldovrlp=2, idcor=0, julday=280, has_reqc=1, has_reqi=1, has_reqs=1, o3input=0)

    def longwave(**gas):
        out = lw.rrtmg_lwrad_device(cp.stack([row(model[n]) for n in lw.MODEL_FIELDS], 1),
                                    cp.stack([row(pw), row(tw)], 1),
                                    row([surface[n] for n in lw.SURFACE_FIELDS]), tables, **controls, **gas)
        return float(out["olr"][0]), float(out["glw"][0])

    old, own, new = longwave(), longwave(co2=379e-6), longwave(co2=425.64e-6)
    assert old == own  # 379 ppm by name is the driver's own word
    # 5.35 ln(425.64 / 379) = 0.62 W m-2 is the tropopause forcing (Myhre et al. 1998, doi:10.1029/98GL01908).
    assert 0.4 < old[0] - new[0] < 0.9 and 0.2 < new[1] - old[1] < 1.2
    with tempfile.TemporaryDirectory() as folder:
        engine = sw.MPASShortwave.from_mpas_data(shortwave_pair[0], decoder=shortwave_pair[1],
                                                 decoded_directory=Path(folder) / "decoded")

        def shortwave(**gas):
            out = engine.rrtmg_swrad({n: row(model[n]) for n in sw.FIELD_NAMES},
                                     {n: cp.full(1, surface[n], cp.float32) for n in sw.SURFACE_NAMES}, row(pw), row(tw),
                                     xtime=0.0, gmt=12.0, radt=0.0, degrad=np.float32(np.pi / 180), declin=np.float32(0.1),
                                     solcon=np.float32(1361.0), pin=cp.zeros(2, "f"), o3clim=cp.zeros((1, 2), "f"),
                                     **controls, **gas)
            return float(out["swdnb"][0])

        assert shortwave() == shortwave(co2=379e-6)
        assert 0.02 < shortwave() - shortwave(co2=425.64e-6) < 0.6

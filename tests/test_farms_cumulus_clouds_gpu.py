"""FARMS (swint_opt = 2) sees the clouds the multi-scale Kain-Fritsch scheme (cu_physics = 11) carries for radiation.

THE BREAKAGE THIS PREVENTS: FARMS read them from the driver's fields, where this scheme does not put them. With
cu_rad_feedback on the run stopped at its first radiation step ("cumulus radiation feedback needs carried qc_cu"); with it
off its sun was that of a sky without the convective cloud. WRF gives radiation these clouds whatever the switch says.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _sun(switch, cloud, aercu=0):
    cp = pytest.importorskip("cupy")
    from woof.config import RunConfig
    from woof.core.farms import FARMS_FIELDS, FastSurfaceShortwave
    nz, ny, nx = 40, 2, 3
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=12000., dy=12000., ztop=16000., dt=60., run_seconds=60., moist=True, mp_physics=40,
                    cu_physics=11, swint_opt=2, icloud=1, cu_rad_feedback=switch, aercu_opt=aercu)
    level = lambda values: cp.asarray(np.broadcast_to(np.asarray(values, np.float32)[:, None, None], (len(values), ny, nx)).copy())
    z = (np.arange(nz) + 0.5) * 400.0
    pressure, temperature = 1.0e5 * np.exp(-z / 7500.0), np.maximum(300.0 - 0.0065 * z, 210.0)
    deck = np.where((z > 2000.0) & (z < 6000.0), 1.0, 0.0) * cloud
    atmosphere = dict(qv=level(0.6 * 0.014 * np.exp(-z / 2500.0)), qc=level(0 * z), qi=level(0 * z), qs=level(0 * z),
                      temperature=level(temperature), pressure=level(pressure), rho=level(pressure / (287.0 * temperature)),
                      dz=level(0 * z + 400.0), p_interface=level(1.0e5 * np.exp(-np.arange(nz + 1) * 400.0 / 7500.0)))
    atmosphere["cumulus_feedback"] = dict(cldfra_dp=level(0.4 * deck), cldfra_sh=level(0 * z), qc_cu=level(1.0e-3 * deck),
                                          qi_cu=level(0 * z), qs_cu=level(0 * z), efcs=level(0 * z + 10.0),
                                          efis=level(0 * z + 30.0), efss=level(0 * z + 60.0))
    radii = {name: level(0 * z + size) for name, size in (("effc", 10.0), ("effi", 30.0), ("effs", 60.0),
                                                          ("efcg", 10.0), ("efig", 30.0), ("efsg", 60.0))}
    fields = {name: cp.zeros((ny, nx), cp.float32) for name in (*FARMS_FIELDS, "swdown")}
    fields["albedo"] = cp.full((ny, nx), 0.2, cp.float32)
    driver = SimpleNamespace(fields=fields, cldfra=cp.zeros((nz, ny, nx), cp.float32), aodtot=None)
    state = SimpleNamespace(elapsed_seconds=0.0, qi2=None, **radii)
    farms = FastSurfaceShortwave(start_time=datetime(2024, 6, 21, 18), latitude_deg=np.full((ny, nx), 35.0),
                                 longitude_deg=np.full((ny, nx), -95.0), shape=(ny, nx))
    farms.every_step(driver, atmosphere, state, cfg)
    return float(fields["swdown2"][0, 0]), float(driver.cldfra.max())


@pytest.mark.parametrize("aercu", (0, 1))
def test_the_convective_cloud_shades_the_ground_with_the_switch_on_and_off(aercu):
    clear, _ = _sun(False, 0.0, aercu)
    off, fraction = _sun(False, 1.0, aercu)
    on, _ = _sun(True, 1.0, aercu)
    assert clear > 800.0 and fraction == pytest.approx(0.4)
    assert off < clear - 100.0 and on == off

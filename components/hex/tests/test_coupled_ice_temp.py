"""The coupled ocean's mEVP ice temperature is a field the coupled ocean owns, where the atmosphere's sea ice reads it.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.7): ``--ocean-mode coupled --coupled-ocean-sea-ice mevp`` stopped with
KeyError 'coupled_ice_temp' at its first surface-layer call: woof.hex.arwen_seaice reads ``service.ocean.array("ice_temp")``
and the coupled ocean registered no such field. Host arrays stand in for the card's (numpy dispatch); no card needed."""

from types import SimpleNamespace

import numpy as np

from woof.hex import ocean_coupled as OC


def _ocean(cls, owned):
    obj = object.__new__(cls)
    obj.service = SimpleNamespace(owned=owned)
    return obj


def test_the_reader_finds_the_ice_temperature_the_coupled_ocean_registers():
    service = SimpleNamespace(owned={"sst": np.full((4,), 280.0, dtype=np.float32)})
    OC.register_ice_temp(service)
    ocean = _ocean(OC.CoupledOcean, service.owned)
    start = ocean.array("ice_temp")          # what woof.hex.arwen_seaice asks for
    assert OC.ICE_TEMP_KEY == "coupled_ice_temp"
    assert start.dtype == np.float64 and start.shape == (4,)
    assert np.all(start == OC.ICE_TEMP_START_K)


def test_each_ice_update_publishes_its_surface_temperature_on_every_rank():
    for cls in (OC.CoupledOcean, OC.CoupledOceanRankPeer):
        service = SimpleNamespace(owned={"sst": np.full((4,), 280.0, dtype=np.float32)})
        OC.register_ice_temp(service)
        ocean = _ocean(cls, service.owned)
        ocean._ice_atm = {"ice_tsfc_k": np.array([250.0, 300.0, 200.0, 271.0]),
                          "ice_conc": np.array([0.9, 0.8, 0.7, 0.0])}
        np.testing.assert_array_equal(ocean.array("ice_temp"), [250.0, 273.15, 210.0, 271.0])
        assert ocean._ice_atm["ice_conc"][0] == 0.9
        ocean._ice_atm = None                 # a window with no ice report keeps the last temperatures
        np.testing.assert_array_equal(ocean.array("ice_temp"), [250.0, 273.15, 210.0, 271.0])


def test_a_coupled_run_without_mevp_ice_keeps_its_restart_inventory():
    service = SimpleNamespace(owned={"sst": np.full((2,), 280.0, dtype=np.float32)})
    ocean = _ocean(OC.CoupledOcean, service.owned)
    ocean._ice_atm = {"ice_tsfc_k": np.array([250.0, 260.0])}
    assert OC.ICE_TEMP_KEY not in service.owned

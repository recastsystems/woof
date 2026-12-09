"""0.7.6 walk: a coupled run's log said "no ocean model (sf_ocean_physics = 0)" right before "coupled ocean active"."""

from __future__ import annotations

import inspect
from types import SimpleNamespace


def test_the_banner_is_followed_by_the_sst_owner_line(capsys):
    from woof.hex import ocean_coupled

    stub = SimpleNamespace(
        cell_ownership={"owned_cells": 1200, "atm_sea_cells": 1300, "unmapped_atm_sea_cells": 100,
                        "excluded_lake_cells": 4, "land_cells": 600},
        grid=SimpleNamespace(tripolar=True, ny=1080, nx=1440, nz=75), route_label="arwen", n=1900,
        _multi_rank=False, sea_ice_opt="cice", window_s=900.0, atm_device=0, ocean_device=1, setup_seconds=1.0)
    ocean_coupled.CoupledOcean._log_startup_banner(stub)
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("woof hex: coupled ocean active")
    assert lines[1] == "woof hex: " + ocean_coupled.sst_owner_line(900.0, 1200)
    assert "sets the SST of the 1200 coupled hex sea cells every 900 s" in lines[1]


def test_the_mpas_physics_twin_prints_the_same_line():
    from woof.hex.mpasphys import ocean_coupled_v842

    source = inspect.getsource(ocean_coupled_v842.MpasCoupledOcean)
    banner = source.index("coupled ocean active")
    assert source.index('_log(sst_owner_line(self.window_s, co["owned_cells"]))') > banner

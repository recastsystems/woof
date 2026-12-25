# SPDX-License-Identifier: Apache-2.0
"""``chem-sources prepare`` reads the public netCDF-4 files with the packaged decoder, which reads the classic format."""
import stat
import sys

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import chem_emissions


def _mesh(path):
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as data:
        data.createDimension("nCells", 3)
        data.createVariable("areaCell", "f8", ("nCells",))[:] = [8e6, 9e6, 9e6]


def _public_file(path):
    with netCDF4.Dataset(path, "w", format="NETCDF4") as data:
        data.time_coverage_start = "2026-08-11T20:00:00Z"
        for name, size in (("time", 1), ("grid_yt", 1), ("grid_xt", 3)):
            data.createDimension(name, size)
        data.createVariable("grid_latt", "f4", ("grid_yt", "grid_xt"))[:] = [[45.0, 45.0, 45.0]]
        data.createVariable("grid_lont", "f4", ("grid_yt", "grid_xt"))[:] = [[246.0, 246.1, 246.2]]
        for name, value in (("PM25", [-1.0, 5.0, 7.0]), ("QA", [-1, 3, 1]), ("CO2", [1.0, 2.0, 3.0])):
            variable = data.createVariable(name, "f4", ("time", "grid_yt", "grid_xt"), fill_value=-1.0, zlib=True)
            variable.units = "kg"
            variable.set_auto_maskandscale(False)
            variable[:] = [[value]]


def test_the_public_netcdf4_files_reach_the_decoder_in_the_format_it_reads(tmp_path):
    # The packaged decoder is linked with a classic-only netCDF: an HDF5 file stopped it.
    source, mesh = tmp_path / "rave.nc", tmp_path / "mesh.nc"
    _public_file(source)
    _mesh(mesh)
    decoder = tmp_path / "decoder"
    decoder.write_text(f"#!{sys.executable}\n" + """
import json, shutil, sys
request = json.load(open(sys.argv[1]))
if open(request["input"], "rb").read(3) != b"CDF":
    sys.exit("NetCDF: Attempt to use feature that was not turned on when netCDF was built.")
shutil.copy(request["input"], request["output"])
json.dump({"input": request["input"], "mesh": request["mesh"], "species": []}, open(request["receipt"], "w"))
""")
    decoder.chmod(decoder.stat().st_mode | stat.S_IXUSR)
    row = {**chem_emissions.source_row("rave-3km")}
    receipt = chem_emissions.prepare(row=row, input=source, mesh=mesh, output=tmp_path / "out.nc",
                                     valid_time="2026-08-11T20:00:00Z", executable=str(decoder))
    assert receipt["input"] == str(source.resolve()) and receipt["mesh"] == str(mesh.resolve())
    with netCDF4.Dataset(tmp_path / "out.nc") as copy:
        copy.set_auto_mask(False)
        assert copy.time_coverage_start == "2026-08-11T20:00:00Z"
        assert "CO2" not in copy.variables                               # only what the row names is copied
        assert copy["PM25"]._FillValue == -1.0 and copy["PM25"].units == "kg"
        np.testing.assert_array_equal(copy["PM25"][0, 0], [-1.0, 5.0, 7.0])
    assert not list(tmp_path.glob("*.classic"))

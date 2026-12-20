# SPDX-License-Identifier: Apache-2.0
"""An ICON-family start on the RUC land surface with woof older than 3.0.15 is refused up front, in one line.

THE BREAKAGE THIS PREVENTS (hex 0.7.7 over gpuwm 3.0.14, a real-case box, 12 Dec 2026): `mesh-plan --global-mesh
--run --source icon --forecast-arg=--physics-suite=rrfs_v2_dev` generated the mesh and its static fields, then died
in woof's rw_mpas_init ("cell 0: RUC requires finite samples on increasing source depths") under a generic
"refused or failed" line.
"""

from __future__ import annotations

import pytest

from woof.hex import init_sources
from woof.hex.init_sources import InitSourceRefusal, icon_ruc_refusal


@pytest.mark.parametrize("source", ["icon", "icon-eu", "icon-d2", "dwd-icon", "icon_europe", "ICON-D2"])
@pytest.mark.parametrize("suite", ["rrfs_v2_dev", "hrrrv5"])
def test_an_icon_start_on_ruc_with_gpuwm_3014_is_refused_by_name(source, suite):
    message = icon_ruc_refusal(source, suite, gpuwm_version="3.0.14")
    assert message and "\n" not in message
    assert "cannot feed the RUC land surface" in message and "woof 3.0.14" in message
    assert "woof 3.0.15 or later" in message and "GFS or IFS" in message


@pytest.mark.parametrize("source, suite, version", [
    ("icon", "rrfs_v2_dev", "3.0.15"), ("icon-eu", "hrrrv5", "3.1.0"), ("icon", "rrfs_v2_dev", "3.0.15rc1"),
    ("gfs", "rrfs_v2_dev", "3.0.14"), ("ifs", "hrrrv5", "3.0.14"),
    ("icon", "convection_permitting", "3.0.14"), ("icon-d2", "mesoscale_reference", "3.0.14"),
    ("icon", None, "3.0.14"), (None, "rrfs_v2_dev", "3.0.14"),
])
def test_everything_else_passes(source, suite, version):
    assert icon_ruc_refusal(source, suite, gpuwm_version=version) is None


def test_the_zoom_globe_door_refuses_before_the_mesh(tmp_path, monkeypatch, capsys):
    from woof.hex.cli import main

    monkeypatch.setattr(init_sources, "installed_gpuwm_version", lambda: "3.0.14")
    out = tmp_path / "mesh"
    with pytest.raises((InitSourceRefusal, SystemExit)) as raised:
        code = main(["mesh-plan", "--point", "37.0,-97.0", "--fine-dx-m", "3000", "--radius-km", "200",
                     "--global-mesh", "--card", "rtx-5090", "--generate", "--out-dir", str(out), "--run",
                     "--source", "icon", "--cycle", "2026-12-12T12", "--hours", "1",
                     "--physics-suite", "rrfs_v2_dev"])
        raise SystemExit(code)
    text = str(raised.value) + capsys.readouterr().err + capsys.readouterr().out
    assert "cannot feed the RUC land surface" in text or isinstance(raised.value, InitSourceRefusal)
    assert not any(out.rglob("*.nc")), "a mesh was made before the refusal"


@pytest.mark.parametrize("source, name", [("icon", "ICON"), ("icon-eu", "ICON-EU"), ("icon-d2", "ICON-D2")])
def test_icon_ruc_refusal_reads_as_one_plain_sentence(source, name):
    """THE BREAKAGE IT PREVENTS (0.7.7 known issue): the refusal stitched the source's long display name into the
    line ("a DWD ICON global open data (R2B7 icosahedral, about 13 km), any posted lead start (icon) ..."). It names
    the source by its short name and reads as plain sentences."""
    message = icon_ruc_refusal(source, "rrfs_v2_dev", gpuwm_version="3.0.14")
    assert message.startswith(f"An {name} start cannot feed the RUC land surface of rrfs_v2_dev with woof 3.0.14: ")
    assert "open data" not in message and "any posted lead" not in message and "(" + source + ")" not in message
    assert "Install woof 3.0.15 or later" in message and message.endswith(".")

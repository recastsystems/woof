# SPDX-License-Identifier: Apache-2.0
"""The derivative bundle recipe (tree/ad/phys/bind/*.sh and tree/ad/phys/p6/build.sh) runs, and names the compiler of
each image the published bundles carry.

THE BREAKAGE: bind/build_images.sh could not run at all (the apostrophe in ``${CAPTURES:?... recorder's ...}`` opened a
quote that bash never closed: 'unexpected EOF while looking for matching'), and both bundle scripts said NVRTC 13.2
while the published MYNN-EDMF (p3/rel.0-2) and sea-ice (p6_seaice) images came from NVRTC 13.4.92. The first bundle
for 9.0 cards was built with 13.2.86 as the scripts said, and the 120 km reverse stopped at 'oracle_ice_ruc_ice adjoint
refused (failure code 1)'.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[1]
PHYS = TREE / "ad" / "phys"
SCRIPTS = sorted((PHYS / "bind").glob("*.sh")) + [PHYS / "p6" / "build.sh"] if PHYS.is_dir() else []


@pytest.mark.skipif(not PHYS.is_dir(), reason="the derivative build recipes are not in this tree")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.relative_to(TREE).as_posix())
def test_the_bundle_recipe_scripts_parse(script):
    shell = "sh" if script.read_text().startswith("#!/bin/sh") else "bash"
    if shutil.which(shell) is None:
        pytest.skip(f"no {shell} on this machine")
    done = subprocess.run([shell, "-n", str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(not PHYS.is_dir(), reason="the derivative build recipes are not in this tree")
def test_the_recipe_names_the_compilers_of_the_published_images():
    for name in ("bind/build_images.sh", "bind/build_bundle.sh"):
        text = (PHYS / name).read_text()
        assert "NVRTC 13.2," not in text and "libnvrtc 13.2" not in text and "(13.2)>" not in text, name
        assert "P3 p3/rel.0-2: NVRTC 13.4.92" in text and "P6 p6_seaice: NVRTC 13.4.92" in text, name
    p6 = (PHYS / "p6" / "build.sh").read_text()
    assert "5fd88c59d582c8075f2f5bf5d0c2f224b0b65b0b901747c0dd9902ea353c7a18" in p6   # the published sm_120 image
    assert "13.4.92" in p6

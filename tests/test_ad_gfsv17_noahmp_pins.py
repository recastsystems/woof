"""The GFS v17 Noah-MP tangent-linear and adjoint still belong to the forward kernel they were generated from.

Breakage this prevents: an edit of woof/core/kernels/noahmp_gfs/noahmp_gfs_gen.cuh (or of its argument layout)
after woof/ad/gfsv17/noahmp/ was generated leaves the derivative of the old kernel beside the new one.  Those files
still compile and still pass their own dot test (TL and AD agree with each other) while no longer being the
derivative of what gfs_v17 runs.  The twin refuses to load as well (woof.ad.gfsv17.noahmp.ForwardChanged).
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TWIN = ROOT / "woof" / "ad" / "gfsv17" / "noahmp"
FWD = ROOT / "woof" / "core" / "kernels" / "noahmp_gfs"


def test_twin_files_pin_the_forward_text_and_layout():
    m = json.loads((TWIN / "MANIFEST.json").read_text(encoding="utf-8"))
    want = hashlib.sha256((FWD / "noahmp_gfs_gen.cuh").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    assert m["forward_sha256"] == want, (
        "noahmp_gfs_gen.cuh changed after its twin was generated: run python tools/ad/gfsv17/noahmp_twin.py, "
        "then tools/ad/gfsv17/noahmp_twin_check.py on real columns")
    assert m["forward_layout_sha256"] == hashlib.sha256((FWD / "noahmp_gfs_layout.json").read_bytes()).hexdigest()
    for suffix in ("_tl.cu", "_ad.cu"):
        head = (TWIN / f"noahmp_gfs{suffix}").read_text(encoding="utf-8").splitlines()[:2]
        assert head[1] == f"// Forward source sha256: {want}"
    meta = json.loads((TWIN / "noahmp_gfs_ad_meta.json").read_text(encoding="utf-8"))
    assert meta["source_sha256"] == want
    assert [k["name"] for k in meta["kernels"]] == ["noahmpdrv_run_flat"]


def test_twin_regenerates_byte_for_byte():
    sys.path.insert(0, str(ROOT))
    from woof.bridges import cargo_executable
    if cargo_executable() is None:
        pytest.skip("no cargo: the generator cannot be built here")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "ad" / "gfsv17" / "noahmp_twin.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_every_real_array_of_noahmpdrv_run_is_active():
    lay = json.loads((FWD / "noahmp_gfs_layout.json").read_text(encoding="utf-8"))
    meta = json.loads((TWIN / "noahmp_gfs_ad_meta.json").read_text(encoding="utf-8"))
    roles = {a["name"]: a["role"] for a in meta["kernels"][0]["args"]}
    for f in lay["drv_args"]:
        if f["kind"] == "array" and f["ctype"] == "real_t":
            assert roles[f["name"]] == ("in" if f["intent"] == "in" else "inout"), f["name"]


def test_held_phase_change_guard_present_in_both_tl_and_ad():
    m = json.loads((TWIN / "MANIFEST.json").read_text(encoding="utf-8"))
    assert "held_phase_change" in m.get("regularization", {})
    for suffix in ("_tl.cu", "_ad.cu"):
        txt = (TWIN / f"noahmp_gfs{suffix}").read_text(encoding="utf-8")
        assert txt.count("#ifdef NOAHMP_HELD_PHASE_CHANGE") == 1, suffix
        assert "ad::ad_val(supercool[" in txt, suffix


def test_api_default_held_phase_change_is_false():
    import inspect
    sys.path.insert(0, str(ROOT))
    from woof.ad.gfsv17.noahmp import NoahmpGFSTwin
    sig = inspect.signature(NoahmpGFSTwin.__init__)
    assert "held_phase_change" in sig.parameters
    assert sig.parameters["held_phase_change"].default is False

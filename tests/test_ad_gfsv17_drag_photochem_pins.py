# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 drag and photochemistry twins pin their forward kernels (woof/ad/gfsv17_drag_photochem/generated/MANIFEST.json).

A change to ugwpv1_gsldrag.cu or gfs_photochem.cu turns this red: regenerate (python tools/ad/gfsv17_drag_photochem/gen.py
--generator PATH) and re-prove (tools/ad/gfsv17_drag_photochem/check_drag.py, check_slots.py) before the twin is used again.
The interstitial slots' twins are generated from their bound forward (woof.ad.gfs_v17.gen_bookkeeping); no
hand-written twin of them ships in this package.
"""
import hashlib
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "woof" / "ad" / "gfsv17_drag_photochem" / "generated"

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(forward: str) -> Path:
    """Recast WOOF: the manifest keeps the engine's bytes and names the forward at the engine's path
    (gpuwm/core/kernels/...); in WOOF's tree that file is woof/core/kernels/..., the same bytes (CUDA sources keep
    theirs), so its sha256 is still checked against the pin exactly."""
    return ROOT / (("woof/" + forward[len("gpuwm/"):]) if forward.startswith("gpuwm/") else forward)


def test_forward_kernels_are_the_ones_the_twins_were_generated_from():
    man = json.loads((GEN / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = {e["forward"]: (e["forward_sha256"], _sha(_tree(e["forward"]))) for e in man["entries"]
           if _sha(_tree(e["forward"])) != e["forward_sha256"]}
    assert not bad, f"forward source changed under its GFS v17 twin (pinned, found): {bad}"
    for e in man["entries"]:
        for suffix in ("_tl.cu", "_ad.cu", "_ad_meta.json"):
            assert (GEN / (e["stem"] + suffix)).is_file()


def test_no_hand_written_interstitial_twins_ship_here():
    """THE BREAKAGE THIS PREVENTS: a hand-written tangent and adjoint of the interstitial slots shipped beside the
    generated ones (woof/ad/gfsv17_drag_photochem/interstitials.py, photochem.post_tl / post_ad), outside the
    generator's check: an edit of the forward could leave them describing another function."""
    pkg = ROOT / "woof" / "ad" / "gfsv17_drag_photochem"
    assert not (pkg / "interstitials.py").exists()
    assert not (GEN / "INTERSTITIAL_PINS.json").exists()
    from woof.ad.gfsv17_drag_photochem import photochem
    assert not hasattr(photochem, "post_tl") and not hasattr(photochem, "post_ad")


def test_generated_kernels_match_a_fresh_generation():
    gen = shutil.which("cuda-ad-gen")
    if gen is None:
        pytest.skip("no built cuda-ad-gen on PATH (tools/ad/cuda-ad-gen)")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "ad" / "gfsv17_drag_photochem" / "gen.py"), "--generator", gen, "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_drag_twin_held_orographic_option_defaults_off():
    from woof.ad.gfsv17_drag_photochem.drag import GfsV17DragTwin
    sig_init = inspect.signature(GfsV17DragTwin.__init__)
    assert "held_orographic" in sig_init.parameters
    assert sig_init.parameters["held_orographic"].default is False
    for meth in (GfsV17DragTwin.tl, GfsV17DragTwin.ad):
        sig = inspect.signature(meth)
        assert "held_orographic" in sig.parameters
        assert sig.parameters["held_orographic"].default is None

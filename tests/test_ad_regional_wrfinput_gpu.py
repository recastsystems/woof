"""The regional adjoint's real-domain door on a card: ``--wrfinput DIR`` on a real 3 km domain.

Breakage this prevents: the door restoring a real-data start folder in a way
the engine does not (a gradient of another state than ``woof run --wrfinput``
would forecast), the recorded forward differing from the engine's own on that
domain (G1), a gradient that does not repeat or is not zero for a zero seed
(G4), a checkpointed window that stops or differs on a real domain, or the
door failing on what a real map-projected, real-date domain launches.

Set WOOF_AD_WRFINPUT to a real 3 km Lambert start folder at working shape
(``wrfinput_d01``, ``wrfbdy_d01``, ``namelist.input`` on the supported suite;
the records used 200 x 200 x 49 domains started from an HRRR analysis), and
optionally WOOF_AD_WRFINPUT_SPINUP (default 241: one hour of 15 s steps and
one more, so a 6-step window lies between two radiation calls at a 5-minute
radiation interval).  With WOOF_AD_REFERENCE_PYTHON set to an interpreter
holding the released wheel, G1 is also checked against it.  One 96 GB card.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import requires_gpu


def _folder():
    d = os.environ.get("WOOF_AD_WRFINPUT")
    if not d:
        pytest.skip("set WOOF_AD_WRFINPUT to a real 3 km WRF-input start folder (200 x 200 x 49 in the records)")
    return d


def _spinup():
    return os.environ.get("WOOF_AD_WRFINPUT_SPINUP", "241")


def _gpuwm(*args, timeout=7200):
    proc = subprocess.run([sys.executable, "-m", "woof", *args], capture_output=True, text=True, timeout=timeout)
    print(proc.stdout[-6000:])
    return proc


@pytest.mark.gpu
@requires_gpu
def test_sensitivity_on_a_real_domain_through_the_door(tmp_path):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    folder = _folder()
    out = tmp_path / "sens.npz"
    proc = _gpuwm("sensitivity", "--wrfinput", folder, "--spinup", _spinup(), "--steps", "6", "--slots", "2",
                  "--measure", "thp", "--out", str(out))
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    assert "real domain" in proc.stdout
    z = np.load(out)
    meta = json.loads(str(z["__meta__"]))
    assert meta["case"].startswith("wrfinput:") and meta["steps"] == 6
    assert meta["checkpoint_slots"] == 2 and not any(meta["held_radiation_steps"])
    grads = {k[2:]: z[k] for k in z.files if k.startswith("g_")}
    assert len(grads) == 18
    for f, g in grads.items():
        assert np.isfinite(g).all(), f
        assert g.shape == z["x_" + f].shape, f
    assert np.any(grads["thp"] != 0.0)


@pytest.mark.gpu
@requires_gpu
def test_adjoint_test_on_a_real_domain_through_the_door(tmp_path):
    import cupy  # noqa: F401
    folder = _folder()
    receipt = tmp_path / "receipt.json"
    cmd = ["adjoint-test", "--wrfinput", folder, "--spinup", _spinup(), "--steps", "1",
           "--directions", "smooth-dyn", "--json", str(receipt), "--workdir", str(tmp_path / "work")]
    ref = os.environ.get("WOOF_AD_REFERENCE_PYTHON")
    if ref:
        cmd += ["--reference-python", ref]
    proc = _gpuwm(*cmd)
    # exit 1 is the verdict (it reads G3, which switching columns can decide on a convective domain)
    assert proc.returncode in (0, 1) and receipt.exists(), proc.stdout[-4000:] + proc.stderr[-4000:]
    r = json.loads(receipt.read_text(encoding="utf-8"))
    win = r["windows"]["1"]
    assert all(v["bytes_differing"] == 0 for v in win["g1"].values())
    assert win["g4"]["repeat"]["holds"] and win["g4"]["zero_seed"]["holds"]
    assert all(v.get("holds") is not False for v in (r.get("kernels") or {}).values())

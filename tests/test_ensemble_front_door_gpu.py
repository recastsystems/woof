"""``woof go CONFIG --members N`` end to end on a card, from a GFS window kept beside this file: no network.

THE BREAKAGE THIS PREVENTS: the front door's ensemble ended at its first forecast step for every user
(``TypeError: 'GoChainEvents' object is not callable``), after the fetch and the preparation, and the file that runs the
real door (tests/test_ensemble_go_door_gpu.py) downloads its input, so no release run ever took it (20 Dec 2026 list).

The window is what ``woof go`` downloads for the domain below (GFS 2026-12-19 18 UTC, f000 and f003 over central
Oklahoma): 400 kB of NOAA's GFS, put in the case's own download folder. Every address is closed for the run (a proxy
nobody listens on), so a step that asks a server fails here. The physics is the suite that needs no downloaded table.

When a start takes more fields of GFS than the window holds, the fetch step says which and this file fails. Take it anew:
``woof fetch --source gfs --cycle CYCLE --hours 3 --cadence 3 --area=AREA --p-top-pa 5000 --out DIR``, with a cycle
NOMADS still has, and copy the two files, the series, the manifest and SHA256SUMS (last taken 25 Dec 2026, with the water
on the leaves and the ice's thickness).
"""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

from conftest import requires_gpu

REPO = Path(__file__).resolve().parents[1]
WINDOW = REPO / "tests" / "data" / "ensemble_door_gfs"
CYCLE, AREA = "2026-12-19T18", "31.5,-101.5,39.0,-93.5"
PHYSICS = "wsm6-ysu-mm5-noah-no-radiation-v1"
STARTED = re.compile(rb"ensemble: members? [0-9][0-9, ]* started \(")

pytestmark = [pytest.mark.gpu, requires_gpu]


def _environment():
    closed = "http://127.0.0.1:9"
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HTTPS_PROXY=closed, HTTP_PROXY=closed,
                https_proxy=closed, http_proxy=closed, NO_PROXY="", no_proxy="",
                PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]))


def _gpuwm(*argv):
    return subprocess.run([sys.executable, "-m", "woof", *argv], cwd=REPO, env=_environment(),
                          capture_output=True, text=True, encoding="utf-8", timeout=1200)


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A 180 x 144 km, 3 km, one-hour domain whose download is already in ``tmp_path/out``."""
    # The window is NOMADS's cut of the area. A host set to AWS asks for another form of it, in a folder of another name.
    monkeypatch.delenv("WOOF_FETCH_POLICY", raising=False)
    from woof.ensemble.recipe_door import member_download_request
    from woof.experiment import load_experiment
    from woof.geog_assets import default_geog_root
    from woof.go_cli import geography_refusal
    if not Path(default_geog_root()).is_dir():
        pytest.skip(f"no WPS geography tree at {default_geog_root()}")
    path = tmp_path / "door.toml"
    # --cadence 3: the window holds f000 and f003. A new file takes hourly edges since 3.1, and the door then looked for
    # another download than the one kept here (25 Dec 2026).
    made = _gpuwm("domain", "--point", "35.3,-97.5", "--point-extent-km", "150", "--root-dx", "3", "--card", "32gb",
                  "--hours", "1", "--source", "gfs", "--cadence", "3", "--cycle", CYCLE, "--name", "door",
                  "--physics-profile", PHYSICS, "--out", str(path))
    assert made.returncode == 0, made.stdout + made.stderr
    text = path.read_text(encoding="utf-8")
    text, areas = re.subn(r"(?m)^area = .*$", f'area = "{AREA}"', text)
    assert areas == 1, text
    path.write_text(text, encoding="utf-8")
    # The breakage (25 Dec 2026): a tree that is there and lacks this domain's datasets passed the question above, and
    # the door's own refusal was reported as a fault of the ensemble.
    lacking = geography_refusal(default_geog_root(), config=path)
    if lacking:
        pytest.skip(lacking.splitlines()[0])
    _request, key = member_download_request(path, load_experiment(path))
    shutil.copytree(WINDOW, tmp_path / "out" / "downloads" / key)
    return path


@pytest.mark.parametrize("flags, members", [
    (("--members", "1"), 1),
    # The second member is the first one's start again: its own wind and soil, and SPPT and SKEBS in both.
    (("--members", "2", "--recipe", "wofs", "--max-lag-hours", "0", "--physics-arms", "off"), 2)])
def test_the_front_door_runs_its_members_to_the_end(tmp_path, config, flags, members):
    root = tmp_path / "out"
    ran = _gpuwm("go", str(config), *flags, "--keep-member-files", "--outdir", str(root))
    text = ran.stdout + ran.stderr
    assert ran.returncode == 0 and "Traceback" not in text and "is not callable" not in text, text[-6000:]
    (run,) = root.glob("run-*")
    manifest = json.loads((run / "run" / "ensemble-run.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "PASS" and manifest["request"]["members"] == members
    assert sorted(manifest["members_completed"]) == list(range(members))
    for member in range(members):
        assert f"ensemble: member {member} finished 3600 model seconds" in ran.stderr, ran.stderr[-3000:]
    assert bool(manifest["request"].get("stochastic")) is (members > 1)
    maps = run / "run" / "maps"
    drawn = {path.parent.parent.name for path in maps.glob("d01/ens_*/*/*.png")}
    # The severe and pressure maps of an ensemble are drawn with the rest, and no map lost its valid time.
    assert {"ens_mean_z500", "ens_mean_mslp"} <= drawn and any(name.startswith("ens_postage_") for name in drawn), sorted(drawn)
    assert "does not fit the plot width" not in text, text[-3000:]


@pytest.mark.skipif(sys.platform == "win32", reason="the test delivers Ctrl-C as a POSIX signal")
def test_ctrl_c_stops_the_members_at_the_next_step(tmp_path, config):
    root, log = tmp_path / "out", tmp_path / "door.log"
    with open(log, "wb") as stream:
        child = subprocess.Popen(
            [sys.executable, "-m", "woof", "go", str(config), "--members", "1", "--outdir", str(root)],
            cwd=REPO, env=_environment(), stdout=stream, stderr=subprocess.STDOUT,
            # A runner started in the background hands its children SIGINT ignored.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        try:
            deadline = time.monotonic() + 1200
            while child.poll() is None and time.monotonic() < deadline and not STARTED.search(log.read_bytes()):
                time.sleep(0.05)
            assert child.poll() is None, log.read_text(encoding="utf-8", errors="replace")[-6000:]
            time.sleep(0.5)
            child.send_signal(signal.SIGINT)
            child.wait(timeout=300)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    text = log.read_text(encoding="utf-8", errors="replace")
    assert child.returncode == 130 and "Traceback" not in text, text[-6000:]
    (run,) = root.glob("run-*")
    manifest = json.loads((run / "run" / "ensemble-run.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "interrupted" and manifest["members_completed"] == []

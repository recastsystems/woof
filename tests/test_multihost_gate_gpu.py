"""[devices] hosts (EXPERIMENTAL) on a card: two virtual hosts equal one host.

Two ranks on two virtual hosts of this machine (``local0:0,local1:0``: two
processes, halos through NCCL's network path) against the same 1x2 split in
one process (``ids = [0, 0]``), on the rank gate's synthetic forced domain:
every host-store member and every frame equal word for word, and the joined
host's own store equals the first host's.  Needs a card and NCCL; about a
minute.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu


def _nccl_or_skip():
    from woof.core import multihost
    try:
        multihost.nccl_library()
    except multihost.MultiHostError as error:
        pytest.skip(str(error))
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no card")
    except Exception as error:  # noqa: BLE001 - no CUDA here
        pytest.skip(f"no card: {error}")


def _gate(out, *extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_", "WOOF_"))}
    env.setdefault("PYTHON_GIL", "0")
    done = subprocess.run([sys.executable, "-m", "tilestream.hosts_gate", *extra,
                           "--steps", "12", "--out", str(out)],
                          env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return json.loads(out.read_text())


@pytest.mark.parametrize("grid", ["1x2", "2x1"])
def test_two_virtual_hosts_equal_one_host_word_for_word(tmp_path, grid):
    _nccl_or_skip()
    one = _gate(tmp_path / "one.json", "--grid", grid, "--ids", "0,0")
    two = _gate(tmp_path / "two.json", "--grid", grid, "--hosts", "local0:0,local1:0")
    joined = json.loads((tmp_path / "two.json.multihost" / "host1").read_text())
    assert one["members"] and one["members"] == two["members"]
    assert [f["digest"] for f in one["frames"]] == [f["digest"] for f in two["frames"]]
    assert joined["members"] == two["members"]
    hosts = two["devices_report"]["hosts"]
    assert hosts["post_step_seams"]["bytes_sent"] > 0
    assert hosts["global_ranks"] == [0]


def test_frame_windows_cross_hosts_off_the_stepping_thread(tmp_path):
    """Every frame download's windows cross hosts on the frame-share thread's
    channel, none on the stepping thread's, and the frames still equal one
    host's.  Until 3.0.16 the stepping thread moved them (38.7 and 42.7 s per
    hourly frame on 16 cards on two machines)."""
    _nccl_or_skip()
    one = _gate(tmp_path / "one.json", "--grid", "1x2", "--ids", "0,0")
    two = _gate(tmp_path / "two.json", "--grid", "1x2", "--hosts", "local0:0,local1:0")
    assert [f["digest"] for f in one["frames"]] == [f["digest"] for f in two["frames"]]
    session = two["devices_report"]["hosts"]["session"]
    assert session["exchanges"]["frame"] == len(two["frames"]) > 0
    assert session["frame_shares"]["shares"] == len(two["frames"])
    assert session["frame_shares"]["bytes_received"] > 0
    assert session["frame_shares"]["failed"] is None

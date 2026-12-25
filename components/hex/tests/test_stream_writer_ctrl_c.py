"""Ctrl-C at a terminal does not end the program that writes a history frame (the forecast stops at its own boundary)."""
import json
import os
import signal
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="process groups of a POSIX terminal")

BRIDGE = """#!/bin/sh
sleep 2
echo '{"schema": "mpas-native-stream/v1", "ordered_metadata": true, "written": true}'
"""


@pytest.mark.parametrize("module", ["restart_v842", "restart_rrfs"])
def test_a_ctrl_c_of_the_terminal_lets_the_frame_be_written(tmp_path, module):
    bridge = tmp_path / "rw_mpas_stream"
    bridge.write_text(BRIDGE)
    bridge.chmod(0o755)
    (tmp_path / "work").mkdir()
    program = textwrap.dedent(f"""
        import json, pathlib, signal, sys
        from woof.hex import {module} as streams
        signal.signal(signal.SIGINT, lambda *_: None)      # the forecast notes the stop and goes on to its boundary
        streams._bridge = lambda: {str(bridge)!r}
        streams.require_asked_codec = lambda request, response: None
        print("ready", flush=True)
        print(json.dumps(streams._call({{}}, pathlib.Path({str(tmp_path / "work")!r}))), flush=True)
    """)
    forecast = subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, start_new_session=True)
    assert forecast.stdout.readline().strip() == "ready"
    try:
        forecast.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    os.killpg(forecast.pid, signal.SIGINT)                  # what a terminal does with Ctrl-C
    out, error = forecast.communicate(timeout=60)
    assert forecast.returncode == 0, error
    assert json.loads(out)["written"] is True

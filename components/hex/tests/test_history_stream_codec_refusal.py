"""The MPAS route refuses a stream bridge that ignores the asked history codec (it would write zlib quietly).

Both of its stream writers: restart_v842 (MPAS v8.4.2 suites) and restart_rrfs (the RRFS fork: hrrrv5)."""
import json
import sys

import pytest

from woof.hex import restart_rrfs, restart_v842


def _fake_bridge(tmp_path, monkeypatch, reply, module=restart_v842):
    script = tmp_path / "bridge.py"
    script.write_text("import json, sys\nprint(json.dumps(%r))\n" % (reply,))
    runner = tmp_path / "rw_mpas_stream"
    runner.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    runner.chmod(0o755)
    monkeypatch.setattr(module, "_bridge", lambda: str(runner))


@pytest.mark.skipif(sys.platform == "win32", reason="the fake bridge is a POSIX shell script")
def test_an_old_bridge_that_writes_zlib_for_deflate_fast_is_refused_by_name(tmp_path, monkeypatch):
    _fake_bridge(tmp_path, monkeypatch, {"schema": "mpas-native-stream/v1", "ordered_metadata": True})
    request = {"compression": {"level": 1, "threads": 0, "codec": "deflate-fast"}}
    with pytest.raises(ValueError, match="deflate-fast was asked"):
        restart_v842._call(request, tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="the fake bridge is a POSIX shell script")
def test_a_bridge_that_names_the_asked_codec_and_the_default_request_pass(tmp_path, monkeypatch):
    _fake_bridge(tmp_path, monkeypatch, {"schema": "mpas-native-stream/v1", "ordered_metadata": True,
                                         "codec": "deflate-fast"})
    assert restart_v842._call({"compression": {"level": 1, "codec": "deflate-fast"}}, tmp_path)["codec"] == "deflate-fast"
    _fake_bridge(tmp_path, monkeypatch, {"schema": "mpas-native-stream/v1", "ordered_metadata": True})
    assert restart_v842._call({"compression": {"level": 4, "threads": 0}}, tmp_path)["schema"] == "mpas-native-stream/v1"


@pytest.mark.skipif(sys.platform == "win32", reason="the fake bridge is a POSIX shell script")
def test_the_rrfs_fork_writer_refuses_the_old_bridge_too(tmp_path, monkeypatch):
    """hrrrv5 writes through restart_rrfs; before, its _call took an old bridge's zlib for deflate-fast silently."""
    _fake_bridge(tmp_path, monkeypatch, {"schema": "mpas-native-stream/v1", "ordered_metadata": True}, restart_rrfs)
    with pytest.raises(ValueError, match="deflate-fast was asked"):
        restart_rrfs._call({"compression": {"level": 1, "threads": 0, "codec": "deflate-fast"}}, tmp_path)
    assert restart_rrfs._call({"compression": {"level": 4, "threads": 0}}, tmp_path)["schema"] == "mpas-native-stream/v1"
    _fake_bridge(tmp_path, monkeypatch, {"schema": "mpas-native-stream/v1", "codec": "deflate-fast"}, restart_rrfs)
    assert restart_rrfs._call({"compression": {"level": 1, "codec": "deflate-fast"}}, tmp_path)["codec"] == "deflate-fast"

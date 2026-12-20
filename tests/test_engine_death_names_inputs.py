"""A mapped engine that dies without a refusal is reported with its signal and its inputs.

A refusal names the file it could not read; a death cannot.  So the sentence names how the engine
ended (the signal of a negative return code) and the input files of the call.  Named breakage: an
engine that died on a damaged input left a sentence with its exit code and no file.
"""

import os
import stat

import pytest

from woof import mapped_engine_bridge as bridge

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signals and shell scripts")


def _engine(tmp_path, body):
    script = tmp_path / "engine.sh"
    script.write_text("#!/bin/sh\n" + body + "\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _inputs(tmp_path, names):
    paths = [tmp_path / name for name in names]
    for path in paths:
        path.write_bytes(b"GRIB")
    mapping = tmp_path / "mapping.json"
    mapping.write_text("{}")
    return mapping, paths


def test_a_crashed_engine_names_the_signal_and_its_inputs(tmp_path):
    engine = _engine(tmp_path, "kill -SEGV $$")
    mapping, inputs = _inputs(tmp_path, ["rrfs.t12z.prslev.3km.f012.conus.grib2",
                                         "rrfs.t12z.2dfld.3km.f012.conus.grib2"])
    with pytest.raises(RuntimeError) as caught:
        bridge.run_engine("decode", mapping=mapping, files=inputs,
                          output=tmp_path / "out", engine=engine)
    message = str(caught.value)
    assert "decode exited -11 (killed by SIGSEGV) while reading 2 input file(s)" in message
    for path in inputs:
        assert str(path) in message
    assert message.endswith("it printed nothing")


def test_a_long_input_list_names_eight_and_counts_the_rest(tmp_path):
    engine = _engine(tmp_path, "echo 'thread main panicked at grib.rs' >&2; exit 101")
    mapping, inputs = _inputs(tmp_path, [f"gep03.t00z.pgrb2a.0p50.f{3 * i:03d}" for i in range(11)])
    with pytest.raises(RuntimeError) as caught:
        bridge.run_engine("decode", mapping=mapping, files=inputs,
                          output=tmp_path / "out", engine=engine)
    message = str(caught.value)
    assert "decode exited 101 while reading 11 input file(s)" in message
    assert str(inputs[7]) in message and str(inputs[8]) not in message
    assert "and 3 more" in message
    assert message.endswith("thread main panicked at grib.rs")


def test_an_inventory_that_dies_names_its_inputs(tmp_path):
    engine = _engine(tmp_path, "kill -SEGV $$")
    _, inputs = _inputs(tmp_path, ["gfs.t00z.pgrb2.0p25.f000"])
    with pytest.raises(RuntimeError) as caught:
        bridge.engine_record_inventory(inputs, engine=engine)
    message = str(caught.value)
    assert "inventory exited -11 (killed by SIGSEGV) while reading 1 input file(s)" in message
    assert str(inputs[0].resolve()) in message

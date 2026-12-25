"""An MPAS-route file names the run that wrote it, outside exact mode; exact mode keeps the reference build's words.

THE BREAKAGE (0.7.13, a default regional run of 6 h): ``source = "MPAS"``, ``git_version = "v8.4.2-dirty"``, ``history =
"mpirun -n 1 ./atmosphere_model"`` and ``config_run_duration = "5_00:00:00"``.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from types import SimpleNamespace

from woof.hex.mpasphys.stream_metadata_v842 import global_attributes
from woof.hex.run_header import command_line, duration_text, native_header

START = datetime(2026, 12, 16, 12)


def _reference():
    layout = SimpleNamespace(root=ET.fromstring('<registry model="mpas" core="atmosphere" version="8.4.2"/>'),
                             config_kinds=dict(config_run_duration="character", config_dt="real"),
                             configs=dict(config_run_duration="5_00:00:00", config_dt=18.0))
    return global_attributes(layout, dict(global_attrs={}))


def test_correct_mode_names_the_program_the_command_the_length_and_the_physics():
    import woof.hex
    config = SimpleNamespace(mode="correct", corrections=frozenset({"RP2", "IN1"}), correct_skip=frozenset({"RP3"}))
    before = _reference()
    after = {**before, **native_header(config, start=START, final=START + timedelta(hours=6),
                                       argv=["/opt/env/bin/gpuwm-hex", "forecast", "--init", "/runs/one/init.nc",
                                             "--hours", "6", "--out=/data/fc"])}
    assert after["source"] == f"woof hex {woof.hex.__version__}"
    assert woof.hex.__version__ in after["git_version"] and after["gpuwm_hex_version"] == woof.hex.__version__
    assert after["history"] == "woof hex forecast --init init.nc --hours 6 --out=fc"
    assert after["config_run_duration"] == "0_06:00:00"
    assert after["physics_mode"] == "correct" and after["physics_corrections"] == "IN1 RP2"
    assert after["physics_corrections_left_out"] == "RP3"
    # what a reader of MPAS files looks for stays: the names, their order and the equations' version
    assert list(after)[:len(before)] == list(before)
    assert (after["model_name"], after["core_name"], after["version"]) == ("mpas", "atmosphere", "8.4.2")
    assert "mpirun" not in " ".join(str(v) for v in after.values()) and "dirty" not in after["git_version"]


def test_exact_mode_keeps_every_word_of_the_reference_build():
    assert native_header(SimpleNamespace(mode="exact"), start=START, final=START + timedelta(hours=6)) == {}
    assert native_header(None, start=START, final=START) == {}


def test_the_stream_writer_applies_it_after_the_file_id_is_seeded():
    """A file's id follows the run (start, mesh, options), not the spelling of the command."""
    import inspect
    from woof.hex.mpasphys import streams_output_v842
    source = inspect.getsource(streams_output_v842.PhysicsStreams.__init__)
    assert source.index("NativeFileIds(seed)") < source.index("self.attrs.update(native_header(")


def test_lengths_and_commands_are_spelled_plainly(monkeypatch):
    assert duration_text(START, START + timedelta(days=10, minutes=90)) == "10_01:30:00"
    monkeypatch.setattr(sys, "argv", ["C:\\env\\gpuwm-hex.exe", "forecast", "C:\\runs\\init.nc"])
    assert command_line() == "woof hex forecast init.nc"

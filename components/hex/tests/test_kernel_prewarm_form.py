"""A module built ahead is the one the forecast would build itself, also when the engine decides the text at the compile."""
from __future__ import annotations

import sys
import types

import pytest

from woof.hex import kernel_prewarm
from test_kernel_prewarm import _wait, stub  # noqa: F401 - the recorder's own fixture

PLAIN = "extern \"C\" __global__ void tempo_gfs_radii(const double* blob){}"


@pytest.fixture
def engine(stub, monkeypatch):  # noqa: F811
    """woof as it stands: its cached route passes each text through ``fp32.source_for``, which a hold switches off."""
    try:
        import cupy.cuda.compiler  # noqa: F401 - woof binds its own source_for here, before the stand-in below
    except ImportError:
        pass
    fp32 = types.ModuleType("woof.fp32")
    fp32.held = []
    fp32.source_for = lambda source, options=(): source if fp32.held else source.replace("double", "float")
    monkeypatch.setitem(sys.modules, "woof.fp32", fp32)
    asked = stub._compile_with_cache_cuda

    def cached(source, options, arch, *args, **kwargs):
        text = fp32.source_for(source, options)
        asked(text, options, arch, *args, **kwargs)
        return ("module of", text)
    stub._compile_with_cache_cuda = cached
    return fp32


def _forecast(compiler, fp32, source):
    fp32.held.append("the host lays this unit's constants out in binary64")
    try:
        return compiler._compile_with_cache_cuda(source, ("--fmad=false",), "120")
    finally:
        fp32.held.clear()


def _next_run():
    """The recorder's plan is saved and read again, as at the next start."""
    kernel_prewarm.save_manifest()
    kernel_prewarm._state["replay"] = None
    record = kernel_prewarm.start_replay(device_id=0)
    _wait(record)
    return record


def test_a_later_run_gets_the_form_the_first_run_had(stub, engine):  # noqa: F811
    kernel_prewarm.install_recorder()
    first = _forecast(stub, engine, PLAIN)
    assert first == ("module of", PLAIN)
    stub.calls.clear()
    record = _next_run()
    assert record["other_form"] == 1 and record["compiled_or_found"] == record["failed"] == 0
    assert stub.calls == []                         # nothing was built in a form the engine did not ask for
    assert _forecast(stub, engine, PLAIN) == first
    assert record.get("served_replay", 0) == 0


def test_the_form_is_part_of_the_record_and_of_its_key(stub, engine):  # noqa: F811
    kernel_prewarm.install_recorder()
    _forecast(stub, engine, PLAIN)
    stub._compile_with_cache_cuda(PLAIN, ("--fmad=false",), "120")
    rows = kernel_prewarm._recorded
    assert len(rows) == 2                           # one request in two forms is two rows
    assert {row["form"]["width"] for row in rows.values()} == {"binary32", "as written"}
    assert len({row["form"]["text"] for row in rows.values()}) == 2
    record = _next_run()
    assert (record["compiled_or_found"], record["other_form"]) == (1, 1)
    narrow = ("module of", PLAIN.replace("double", "float"))
    assert stub._compile_with_cache_cuda(PLAIN, ("--fmad=false",), "120") == narrow
    assert record["served_replay"] == 1
    assert _forecast(stub, engine, PLAIN) == ("module of", PLAIN)
    assert record["served_replay"] == 1


def test_a_unit_whose_text_does_not_depend_on_the_moment_is_still_served(stub, engine):  # noqa: F811
    kernel_prewarm.install_recorder()
    recorder = stub._compile_with_cache_cuda
    first = recorder("void f(double* a){}", ("--fmad=false",), "120")
    record = _next_run()
    assert recorder("void f(double* a){}", ("--fmad=false",), "120") == first == ("module of", "void f(float* a){}")
    assert record["served_replay"] == 1 and "other_form" not in record


def test_a_unit_that_keeps_subnormals_is_built_ahead_under_the_engines_hook(stub, engine, monkeypatch):  # noqa: F811
    policy = types.ModuleType("woof.cuda_subnormals")
    policy.MARKER, policy.installed, policy.inside = "#define GPUWM_RETAIN_SUBNORMALS 1\n", [], []

    class Retained:
        def __init__(self, source):
            self.source = source

        def __enter__(self):
            policy.inside.append(self.source)

        def __exit__(self, *error):
            return False
    policy.install, policy.retained = policy.installed.append, Retained
    pytest.importorskip("woof")
    monkeypatch.setattr(sys.modules["woof"], "cuda_subnormals", policy, raising=False)
    monkeypatch.setitem(sys.modules, "woof.cuda_subnormals", policy)
    kernel_prewarm.install_recorder()
    stub._compile_with_cache_cuda(policy.MARKER + "void urban(){}", ("--ftz=false",), "120")
    stub._compile_with_cache_cuda("void other(){}", (), "120")
    assert not policy.installed
    record = _next_run()
    assert record["compiled_or_found"] == 2
    assert policy.inside == [policy.MARKER + "void urban(){}"] and policy.installed == [stub]

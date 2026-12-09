import json

import numpy as np
import pytest

from woof.hex import physics_training_smooth as smooth


def physics(session, values):
    for site in ("mynn", "tempo"):
        token = session.physics_input(np, site, values.shape)
        if session.mode == "record":
            token[2][...] = values
        else:
            assert np.array_equal(token[2], values)
            token[2][values != 0] |= 8
        session.physics_output(token)


def test_only_decisions_are_frozen(tmp_path):
    tape = tmp_path / "tape"
    reached = np.array([[2, 1, 0], [1, 1, 2]], np.uint8)
    cloud = np.array([[[0, 1, 1], [1, 0, 0]]], np.float32)
    for mode in ("record", "replay"):
        session = smooth.start(mode, tape)
        try:
            physics(session, reached)
            actual = cloud.copy() if mode == "record" else 1 - cloud
            paths = [np.array([[2, 3]], np.float32) * scale for scale in (1, 2, 4)]
            carriers = [a[..., None] * actual for a in paths]
            other = [a * 10 for a in paths] if mode == "replay" else paths
            session.radiation(np, "sw", [actual, *carriers], other, np.array([3]))
            receipt = session.finish(tmp_path / (mode + ".json"))
            assert np.array_equal(actual, cloud)
            assert all(np.array_equal(a, cloud * b[..., None]) for a, b in zip(carriers, other))
            assert receipt["calls"] == {"sw": 1, "lw": 0, "mynn": 1, "tempo": 1}
            if mode == "replay":
                assert receipt["events"][-1]["flips"] == cloud.size
        finally:
            session.close()
        assert smooth.current() is None


def test_wrong_call_shape_and_incomplete_replay_are_rejected(tmp_path):
    tape = tmp_path / "tape"
    recorder = smooth.Decisions("record", tape)
    physics(recorder, np.array([1, 2, 1], np.uint8))
    recorder.finish()
    player = smooth.Decisions("replay", tape)
    with pytest.raises(ValueError, match="layout differs"):
        player.physics_input(np, "mynn", (4,))
    with pytest.raises(ValueError, match="consumed 0 of 2"):
        player.finish()
    body = json.loads((tape / "physics-decisions.json").read_text())
    first = tape / body["events"][0]["filename"]
    first.write_bytes(b"x")
    with pytest.raises(ValueError, match="hash differs"):
        player.physics_input(np, "mynn", (3,))


def test_ordinary_kernel_sources_keep_original_signature():
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c6d08709 as mynn
    from woof.hex.mpasphys.rrfs import tempo_v303 as tempo
    native_mynn = mynn.module_cuda()
    native_tempo = tempo.warp_source("// shared maths", max_levels=59, numerics="strict")
    assert "training_decide" not in native_mynn + native_tempo
    assert "if (training_decide(decision[k-kts]" in smooth.mynn_source(native_mynn)
    assert "training_decide(C.decisions[k-1]" in smooth.tempo_source(native_tempo)


def test_compiler_cache_checks_compiler_and_binary(tmp_path, monkeypatch):
    from woof.hex.cuda_backend import aot
    calls = []
    def compile_once(source, options, arch, filename):
        calls.append((source, options, arch, filename))
        return b"training-image"
    monkeypatch.setattr(aot, "raw_nvrtc", compile_once)
    monkeypatch.setattr(aot, "effective_options", tuple)
    monkeypatch.setattr(smooth, "_compiler_hash", lambda: "compiler-a")
    args = ("test source", ["--ftz=false"], "sm_120", "test.cu")
    assert smooth.image(*args, cache=tmp_path) == smooth.image(*args, cache=tmp_path)
    assert len(calls) == 1
    next(tmp_path.glob("*.cubin")).write_bytes(b"broken")
    with pytest.raises(ValueError, match="does not match its receipt"):
        smooth.image(*args, cache=tmp_path)
    monkeypatch.setattr(smooth, "_compiler_hash", lambda: "compiler-b")
    assert smooth.image(*args, cache=tmp_path) == b"training-image"
    assert len(calls) == 2


def test_ordinary_caller_can_overlap_training(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    entered, inspected = Event(), Event()
    def training():
        session = smooth.start("record", tmp_path / "train")
        try:
            entered.set()
            assert inspected.wait(timeout=5)
            assert smooth.current() is session
        finally:
            session.close()
        assert smooth.current() is None
    with ThreadPoolExecutor(max_workers=1) as worker:
        job = worker.submit(training)
        try:
            assert entered.wait(timeout=5)
            assert smooth.current() is None
        finally:
            inspected.set()
        job.result()


def test_mcica_maps_across_dynamic_column_groups_and_keeps_clear_new_top(tmp_path):
    def batch(s, group, ids, levels, occupancy, *, nonclear=False):
        base = np.array(occupancy, np.float32).reshape(len(ids), levels, 2)
        frac = np.zeros((len(ids), levels), np.float32)
        frac[:,0] = .5
        if nonclear:
            frac[:,-1] = .25
        paths = [frac * value for value in (3, 5, 6)]
        out = [base.copy()] + [base * f[...,None] for f in paths]
        s.radiation(np, 'lw', out, paths, np.asarray(ids), group=group, fraction=frac)
        return out
    cap = smooth.Decisions("record", tmp_path)
    physics(cap, np.array([1,2]))
    group = cap.radiation_call("lw",1)
    batch(cap,group,[2,1],1,[[1,0],[0,1]])
    batch(cap,group,[0],2,[[1,1],[0,0]])
    group.finish()
    cap.finish()
    r = smooth.Decisions("replay", tmp_path)
    physics(r,np.array([1,2]))
    group = r.radiation_call("lw",1)
    out = batch(r,group,[1,0,2],2,np.zeros((3,2,2)))
    group.finish()
    received = r.finish()
    assert np.array_equal(out[0][:,0],np.array([[0,1],[1,1],[1,0]]))
    assert not out[0][:,1].any()
    assert received["events"][-1]["new_clear_top_layers"] == 2
    assert received["actual_calls"]["lw"] == 1 and received["calls"]["lw"] == 2
    r = smooth.Decisions("replay", tmp_path)
    physics(r,np.array([1,2]))
    group = r.radiation_call("lw",1)
    with pytest.raises(ValueError,match="non-clear"):
        batch(r,group,[2],2,np.zeros((1,2,2)),nonclear=True)

import pytest

from woof.ensemble.supervised_devices import plan_ensemble_devices
from woof.supervisor import GPUIdentity


def cards():
    return tuple(GPUIdentity(f"GPU-{index}abc", "driver", f"card-{index}", index) for index in range(4))


def test_every_visible_card_can_share_one_supervised_member_worker():
    gpus = cards()
    lease = plan_ensemble_devices(20, gpus)
    assert lease.visible == lease.locked == gpus
    assert lease.cuda_mask == "GPU-0abc,GPU-1abc,GPU-2abc,GPU-3abc"


def test_inherited_mask_keeps_authored_logical_member_indices():
    gpus = cards()
    lease = plan_ensemble_devices({"members": 20, "member_device_ids": [1]}, gpus,
                                 visibility="3,1")
    assert lease.visible == (gpus[3], gpus[1])
    assert lease.locked == (gpus[1],)
    assert lease.cuda_mask == "GPU-3abc,GPU-1abc"


def test_explicit_uuid_retains_the_single_card_door():
    gpus = cards()
    lease = plan_ensemble_devices(20, gpus, requested_uuid=gpus[2].uuid)
    assert lease.locked == lease.visible == (gpus[2],)
    assert lease.cuda_mask == gpus[2].uuid


@pytest.mark.parametrize("mask", ["", "-1", "0,0", "GPU-missing", "5"])
def test_no_hidden_card_can_escape_the_inherited_visibility(mask):
    with pytest.raises(ValueError, match="visibility"):
        plan_ensemble_devices(20, cards(), visibility=mask)


def test_explicit_logical_card_cannot_be_reinterpreted_after_a_pin():
    with pytest.raises(ValueError, match="inherited visible"):
        plan_ensemble_devices({"members": 20, "member_device_ids": [1]}, cards(),
                             requested_uuid="GPU-2abc")


def test_supervisor_locks_all_member_cards_before_one_worker_and_releases_them(tmp_path, monkeypatch):
    from woof import supervisor
    from test_supervisor import _install_scripted_supervisor
    config, _, processes = _install_scripted_supervisor(monkeypatch, tmp_path,
        [[{"status": "complete", "step": 1, "exit": 0}]])
    config.write_text("[experiment]\nname='fake'\n[ensemble]\nmembers=20\n")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    gpus, locked, events = cards()[:2], set(), []
    monkeypatch.setattr(supervisor, "query_gpus", lambda: gpus)
    class Lock:
        def __init__(self, uuid, **kwargs):
            self.uuid = uuid
        def __enter__(self):
            locked.add(self.uuid)
            events.append(("lock", self.uuid))
        def __exit__(self, *error):
            locked.remove(self.uuid)
            events.append(("release", self.uuid))
    monkeypatch.setattr(supervisor, "GPUFileLock", Lock)
    def check(uuid, **kwargs):
        assert locked == {gpu.uuid for gpu in gpus}
        events.append(("preflight", uuid))
    monkeypatch.setattr(supervisor, "preflight_exclusive_gpu", check)
    popen = supervisor.subprocess.Popen
    def launch(*args, **kwargs):
        assert locked == {gpu.uuid for gpu in gpus}
        events.append(("worker", kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
        return popen(*args, **kwargs)
    monkeypatch.setattr(supervisor.subprocess, "Popen", launch)
    result = supervisor.supervise_experiment(config, tmp_path / "out", poll_seconds=.05)
    assert result.heartbeat.status == "complete"
    assert not locked and len(processes) == 1
    assert events == [("lock", "GPU-0abc"), ("lock", "GPU-1abc"),
        ("preflight", "GPU-0abc"), ("preflight", "GPU-1abc"),
        ("worker", "GPU-0abc,GPU-1abc"), ("release", "GPU-1abc"), ("release", "GPU-0abc")]


def test_split_members_lease_the_split_cards_for_one_worker(tmp_path, monkeypatch):
    """``woof run`` takes an ensemble whose members run split over ``[devices]``."""
    from woof import supervisor
    from test_supervisor import _install_scripted_supervisor
    config, _, processes = _install_scripted_supervisor(monkeypatch, tmp_path,
        [[{"status": "complete", "step": 1, "exit": 0}]])
    config.write_text("[experiment]\nname='fake'\n[ensemble]\nmembers=4\n[devices]\ncount=2\nids=[2,0]\n")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(supervisor, "query_gpus", lambda: cards()[:3])
    locked, seen = [], []
    class Lock:
        def __init__(self, uuid, **kwargs):
            self.uuid = uuid
        def __enter__(self):
            locked.append(self.uuid)
        def __exit__(self, *error):
            pass
    monkeypatch.setattr(supervisor, "GPUFileLock", Lock)
    monkeypatch.setattr(supervisor, "preflight_exclusive_gpu",
                        lambda uuid, **kwargs: seen.append((uuid, kwargs.get("ranked_worker"))))
    popen = supervisor.subprocess.Popen
    def launch(*args, **kwargs):
        seen.append(("worker", kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
        return popen(*args, **kwargs)
    monkeypatch.setattr(supervisor.subprocess, "Popen", launch)
    result = supervisor.supervise_experiment(config, tmp_path / "out", poll_seconds=.05)
    assert result.heartbeat.status == "complete" and len(processes) == 1
    assert locked == ["GPU-0abc", "GPU-2abc"]
    assert seen == [("GPU-2abc", True), ("GPU-0abc", True),
                    ("worker", "GPU-0abc,GPU-1abc,GPU-2abc")]


def test_the_run_door_hands_a_split_experiment_to_its_ensemble_session(monkeypatch, tmp_path):
    """Each member opens its own ranks, so the session gets the ``[devices]`` table whole."""
    from types import SimpleNamespace
    from woof import runtime
    from woof.core.devices import DeviceOptions
    from woof.ensemble import runtime_context
    handed = []
    session = SimpleNamespace(run_experiment=lambda runner, exp, data, **options:
                              handed.append((runner, exp.devices.count, options["output_directory"])) or "ran")
    monkeypatch.setattr(runtime_context, "current_session", lambda: session)
    monkeypatch.setattr("woof.core.storm_scale_fast.validate_experiment_door", lambda exp: None)
    monkeypatch.setattr("woof.core.arwen_plus.activate", lambda: None)
    monkeypatch.setattr("woof.core.arwen_plus.validate_experiment", lambda exp: None)
    monkeypatch.setattr("woof.experiment._bind_physics_params", lambda exp, route: exp)
    exp = SimpleNamespace(devices=DeviceOptions(count=2))
    assert runtime.run_experiment(exp, None, tmp_path) == "ran"
    assert handed == [(runtime.run_experiment, 2, tmp_path)]


def test_the_input_doors_share_a_card_when_slots_are_asked(monkeypatch, tmp_path):
    """THE BREAKAGE THIS PREVENTS: WOOF_GPU_SLOTS=4 at `woof run --wrfinput` still took the exclusive lock, and the
    second run was told to set the very thing that was set."""
    from woof import supervisor
    from woof.ensemble.supervised_devices import input_device_lease

    seen = {}

    class Slot:
        def __init__(self, uuid, **kwargs):
            seen.update(kwargs, uuid=uuid)

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return None

        def admission_reservation(self, reservation):
            return reservation + 5

    monkeypatch.setenv(supervisor.GPU_SLOTS_ENV, "4")
    monkeypatch.setattr(supervisor, "GPUSlotLock", Slot)
    monkeypatch.setattr(supervisor, "GPUFileLock", lambda *a, **k: pytest.fail("the exclusive lock was taken"))
    monkeypatch.setattr(supervisor, "select_gpu", lambda uuid: cards()[0])
    monkeypatch.setattr(supervisor, "preflight_exclusive_gpu",
                        lambda uuid, *, reservation_bytes, **k: seen.update(priced=reservation_bytes))
    with input_device_lease(None, gpu_uuid=None, reservation_bytes=100, allow_shared_gpu=False, run_id="r") as mask:
        assert mask == "GPU-0abc"
    assert seen["slots"] == 4 and seen["reservation_bytes"] == 100 and seen["priced"] == 105

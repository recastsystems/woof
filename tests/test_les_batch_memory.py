"""woof les-batch prices its members before it builds them.

A plan too big for the card built every member at once and ran all of them
out of memory together: 8 members of 117 x 117 x 118 with full physics on a
24 GB card completed none.
"""
import json

import pytest

from woof.core.preflight import (LARGE_CARD_LOCAL_MEMORY_PROFILE,
                                  DeviceLocalMemoryProfile)
from woof.ensemble import les_batch as lb

MIB = 2**20
RTX_4090 = DeviceLocalMemoryProfile(
    name="NVIDIA GeForce RTX 4090", multiprocessor_count=128, max_threads_per_multiprocessor=1536,
    default_stack_limit_bytes=1024, compile_platform=None, backend="cuda")
#: The CUDA context in the process readings below (NVML less cudaMemGetInfo).
CONTEXT_MIB = 386


def _members(count):
    return tuple(lb.LesMember(index, seed=index) for index in range(count))


@pytest.mark.parametrize("physics, nx, nz, members, process_mib", [
    ("dry", 117, 118, 1, 938), ("dry", 117, 118, 8, 4752),
    ("thompson", 117, 118, 1, 3920), ("thompson", 117, 118, 6, 10046),
    ("full", 117, 118, 1, 5452), ("full", 117, 118, 2, 8588), ("full", 117, 118, 3, 11724),
    ("full", 200, 60, 1, 4000), ("full", 200, 60, 2, 6862),
])
def test_the_price_covers_what_each_measured_batch_held(physics, nx, nz, members, process_mib):
    shape = lb.LesShape(nx=nx, ny=nx, nz=nz, physics=physics)
    price = lb.batch_memory(shape, lb.LesMember(0), profile=RTX_4090)
    need = (price["shared_bytes"] + members * price["member_bytes"]) / MIB
    held = process_mib - CONTEXT_MIB
    assert held <= need <= 1.3 * held + 512


def test_a_count_that_does_not_fit_is_refused_and_the_one_that_does_is_named():
    shape = lb.LesShape()
    free = 21_500 * MIB
    with pytest.raises(lb.LesBatchRefused) as refused:
        lb.admit_members(shape, _members(8), free_bytes=free, profile=RTX_4090)
    text = str(refused.value)
    assert "8 members of 117 x 117 x 118 (full physics) need" in text
    assert "RTX 4090 has 21.0 GiB free" in text
    assert "6 members fit" in text and "--members" in text
    price = lb.admit_members(shape, _members(6), free_bytes=free, profile=RTX_4090)
    assert price["members_that_fit"] == 6 and price["need_bytes"] <= free
    with pytest.raises(lb.LesBatchRefused):
        lb.admit_members(shape, _members(7), free_bytes=free, profile=RTX_4090)


def test_not_even_one_member_fitting_is_said():
    with pytest.raises(lb.LesBatchRefused, match=r"1 member of .* needs .* Not one member of this shape fits"):
        lb.admit_members(lb.LesShape(), _members(1), free_bytes=3000 * MIB, profile=RTX_4090)


def test_the_documented_32_members_on_a_96_gb_card_are_admitted():
    """docs/public/LES-BATCH.md: 32 members ran at 92,253 MiB of 97,887."""
    price = lb.admit_members(lb.LesShape(), _members(32), free_bytes=97_000 * MIB,
                             profile=LARGE_CARD_LOCAL_MEMORY_PROFILE)
    assert price["members_that_fit"] in (32, 33)


def test_the_price_is_of_the_configuration_a_member_steps_with():
    """One function makes both, so a physics change cannot leave the price behind."""
    full = lb.stepped_config(lb.LesShape(), lb.LesMember(0))
    assert (full.ra_lw_physics, full.ra_sw_physics, full.sf_surface_physics, full.mp_physics) == (4, 4, 2, 8)
    assert lb.stepped_config(lb.LesShape(physics="thompson"), lb.LesMember(0)) == lb.member_config(
        lb.LesShape(physics="thompson"), lb.LesMember(0))


def _plan(tmp_path, members):
    path = tmp_path / "plan.toml"
    path.write_text(f"[les]\nminutes = 0.6\n[les_batch]\nmembers = {members}\n", encoding="utf-8")
    return path


def test_the_command_refuses_before_it_builds_or_writes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lb, "_read_card", lambda _device: (RTX_4090, 21_500 * MIB))
    monkeypatch.setattr(lb, "build_member", lambda *_a: pytest.fail("a refused plan built a member"))
    out = tmp_path / "out"
    assert lb.main(["run", str(_plan(tmp_path, 8)), "--out", str(out)]) == 2
    assert "les-batch refused: 8 members" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("completed, code", [(0, 1), (1, 0)])
def test_the_command_fails_only_when_no_member_completed(tmp_path, monkeypatch, capsys, completed, code):
    def batch(plan, out, **_kwargs):
        out.mkdir(parents=True)
        manifest = {"summary": {"members": 2, "completed": completed, "written_off": 2 - completed}}
        (out / "les-batch-manifest.json").write_text(json.dumps(manifest))
        return manifest

    monkeypatch.setattr(lb, "run_batch", batch)
    assert lb.main(["run", str(_plan(tmp_path, 2)), "--out", str(tmp_path / "out")]) == code
    assert ("no member completed" in capsys.readouterr().err) == (completed == 0)


def test_a_member_that_runs_short_takes_back_what_the_other_pools_keep():
    """A pool empties itself when it runs short and leaves the others full."""
    memory = pytest.importorskip("cupy.cuda.memory")

    class Pool:
        def __init__(self, card):
            self.card, self.used, self.kept = card, 0, 0

        def malloc(self, size):
            self.kept -= (reuse := min(self.kept, size))
            if sum(pool.used + pool.kept for pool in self.card) + size > 100:
                self.kept += reuse
                raise memory.OutOfMemoryError(size, 0, 0)
            self.used += size
            return size

        def free(self, size):
            self.used, self.kept = self.used - size, self.kept + size

        def free_all_blocks(self):
            self.kept = 0

    card = []
    card += [Pool(card), Pool(card)]
    room = lb._SharedRoom()
    first, second = (room.allocator(pool, pool.malloc) for pool in card)
    first(40), first(30)
    card[0].free(30)
    assert second(55) == 55 and card[0].kept == 0
    with pytest.raises(memory.OutOfMemoryError):
        second(10)


def test_a_full_physics_member_radiates_on_the_workspace_its_price_counts(tmp_path):
    """The member's price is the engine's itemized price, whose radiation runs
    in column chunks over one workspace held for the run. A member that ran
    without it allocated each call's optical depths for the whole domain
    (653 MiB at 64 x 64 x 60) and held 1,853 MiB against a 1,331 MiB share, and
    two members in the room their price asks completed one. The workspace the
    member is built with is the one its price counts, byte for byte.
    """
    import numpy as np
    from woof.core import preflight
    path = tmp_path / "plan.toml"
    path.write_text("[les]\nnx = 64\nnz = 60\ndx = 120.0\nztop = 4000.0\ndt = 0.6\nminutes = 0.2\n"
                    "km_opt = 2\nlateral = 'periodic'\nphysics = 'full'\nradt_minutes = 0.05\n"
                    "[les_batch]\nmembers = 2\n", encoding="utf-8")
    plan = lb.load_plan(path)
    member = plan.members[0]
    workspace = lb.member_radiation_workspace(plan.shape, member, array_module=np)
    price = preflight.estimate_experiment(lb._member_experiment(plan.shape, member), profile=RTX_4090)
    assert workspace is not None and price.workspace_bytes > 0
    assert workspace.nbytes == price.workspace_bytes
    dry = lb.LesShape(nx=64, ny=64, nz=60, physics="dry")
    assert lb.member_radiation_workspace(dry, member, array_module=np) is None

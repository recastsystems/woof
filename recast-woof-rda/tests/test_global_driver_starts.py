"""Three global driver defects the bench's starts found (WOOF-RDA 1.2.8).

1. --n-steps 1 made the slot list [0, 0, 1]; slot 0 got two observation operators and the cost was doubled.
2. A card named by its UUID (CUDA_VISIBLE_DEVICES=GPU-..., as card schedulers may set it) never matched nvidia-smi's
   index: the receipt said 0 GiB for a card holding 24,994 MiB, and the fast engine's memory check would have said
   the card was not there.
3. The multi-rank tape that leaves the card went to pinned host memory with no way out: the 60 km fit at its start
   needed 77,298 MiB of host memory on a 62 GB host. A folder on disk now takes it (--tape-spill-dir), and without
   one the run stops by name before the host runs out.
"""
from __future__ import annotations

import pytest

from woof_rda.devices import smi_values_by_card
from woof_rda.hostmem import HOST_FLOOR_BYTES, host_bytes_left, host_room_problem

GIB = 1 << 30


def test_one_step_gives_each_slot_once():
    native = pytest.importorskip("woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar")
    slots = native.observation_slots
    assert slots(1, 0, 360.0, False) == [0, 1]
    assert slots(2, 0, 360.0, False) == [0, 1, 2]
    assert slots(10, 0, 360.0, False) == [0, 5, 10]
    assert slots(1, 0, 360.0, False, "0,0,1") == [0, 1]
    assert slots(10, 0, 90.0, True) == [0, 10]


def test_a_card_named_by_uuid_or_index_is_found():
    out = "0, GPU-e302d74f-28a9-33cb-8853-ae03ac17c249, 24994\n3, GPU-aaaa, 100\n"
    assert smi_values_by_card(out, {"GPU-e302d74f-28a9-33cb-8853-ae03ac17c249": 0}) == [(0, 24994.0), (-1, 100.0)]
    assert smi_values_by_card(out, {"3": 1}) == [(-1, 24994.0), (1, 100.0)]
    assert smi_values_by_card("0, GPU-x, [N/A]\n", {"0": 0}) == []


def test_the_host_room_is_priced_and_a_short_host_is_named():
    assert host_room_problem(None, GIB, 0) is None
    assert host_room_problem(100 * GIB, 2 * GIB, 10 * GIB) is None
    msg = host_room_problem(HOST_FLOOR_BYTES + GIB, 2 * GIB, 70 * GIB)
    assert msg is not None and msg.startswith("HOST MEMORY") and "70.0 GiB" in msg
    assert "--tape-spill-dir" in msg and "WOOF_RDA_TAPE_SPILL_DIR" in msg


def test_host_bytes_left_reads_the_memory_cgroup(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       65536000 kB\nMemAvailable:   10485760 kB\n")
    self_cg = tmp_path / "self_cgroup"
    self_cg.write_text("0::/lease/job1\n")
    cg = tmp_path / "cgroup" / "lease" / "job1"
    cg.mkdir(parents=True)
    (cg / "memory.max").write_text(str(8 * GIB))
    (cg / "memory.current").write_text(str(6 * GIB))
    (cg / "memory.stat").write_text(f"anon {5 * GIB}\nfile {GIB}\nactive_file {GIB // 2}\ninactive_file {GIB // 2}\n")
    assert host_bytes_left(str(meminfo), str(tmp_path / "cgroup"), str(self_cg)) == 3 * GIB
    # shared memory (/dev/shm) is in "file" but cannot be taken back: 4 GiB of it leaves 2 GiB, not 6
    (cg / "memory.stat").write_text(f"anon {GIB}\nfile {5 * GIB}\nshmem {4 * GIB}\nactive_file 0\ninactive_file 0\n")
    assert host_bytes_left(str(meminfo), str(tmp_path / "cgroup"), str(self_cg)) == 2 * GIB
    (cg / "memory.max").write_text("max")
    assert host_bytes_left(str(meminfo), str(tmp_path / "cgroup"), str(self_cg)) == 10 * GIB


def test_an_engine_with_a_tape_arena_keeps_its_kernel_stack():
    """1.2.8 release box: a rank alone on its card gave back the stack its arena was sized beside, then ran out of card
    memory at the TEMPO reverse's launch. The stack stays wherever an arena is made, and for ranks sharing a card."""
    eng = pytest.importorskip("woof_rda.engines.fourdvar.hbm_adjoint_engine")
    assert eng.keeps_kernel_stack(1, True)
    assert eng.keeps_kernel_stack(2, False)
    assert not eng.keeps_kernel_stack(1, False)


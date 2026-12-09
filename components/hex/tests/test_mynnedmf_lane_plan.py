"""The RRFS MYNN-EDMF lane planner splits only loops whose iterations are independent (CPU tier).

The word-for-word proof on real inputs is the module replay in tools/rrfs_mynnedmf_replay (c2efafcf module vs the
lane-group module, fast and strict, three captured hrrrv5 calls) and the whole-run comparisons. These checks pin
the planner's rules on small Fortran, each naming the breakage it prevents: a wrongly split loop computes a
different word (a recurrence read before its predecessor is written, a carried scalar read from the wrong lane).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).with_name("rrfs_mynnedmf")
sys.path.insert(0, str(HERE))

import translate_module as tm  # noqa: E402
import lane_plan as lp  # noqa: E402

SOURCE = """
module lane_plan_case
contains
  subroutine mynnedmf_driver(n, a, b, c, x)
    integer, intent(in) :: n
    real, dimension(n), intent(inout) :: a, b, c
    real, intent(out) :: x
    integer :: k
    real :: t, s
    real, dimension(n) :: w1, w2
    do k=1,n
       t = b(k)*2.
       a(k) = t + c(k)
    enddo
    x = t
    do k=2,n
       a(k) = a(k-1) + b(k)
    enddo
    s = 0.
    do k=1,n
       s = s + a(k)
       b(k) = s
    enddo
    do k=1,n
       if (a(k) > 1.) exit
       c(k) = 0.
    enddo
    do k=1,n
       if (a(k) > 0.) then
          t = 1.
       else
          t = 2.
       endif
       c(k) = t
    enddo
    do k=1,n
       if (a(k) > 0.) t = a(k)
       c(k) = 1.
    enddo
    x = t
    do k=1,n-1
       c(k) = a(k+1)
       a(k) = 0.
    enddo
    w1(1:n) = c(1:n)
    w2(1:n) = w2(1:n)*2.
  end subroutine mynnedmf_driver
end module lane_plan_case
"""

LINES = {line.strip(): number for number, line in enumerate(SOURCE.splitlines(), 1)}


def plan(tmp_path):
    path = tmp_path / "lane_plan_case.F90"
    path.write_text(SOURCE)
    globals_, routines = tm.parse_modules([path])
    routine = routines["mynnedmf_driver"]
    emitter = tm.Emitter(globals_, routines, routine)
    lane_safe = lp.lane_safe_routines(globals_, routines)
    alias = lp.alias_classes(globals_, routines, "mynnedmf_driver")
    result = lp.plan_routine(emitter, routine, lane_safe, alias)
    split = sorted(routine.body[i][0] for i in result.loops)
    assigns = sorted(routine.body[i][0] for i in result.elementwise)
    privates = {routine.body[i][0]: [n for n, _ in p.privates] for i, p in result.loops.items()}
    return split, assigns, privates, routine, emitter, result


def loop_lines(text):
    return [n for n, line in enumerate(SOURCE.splitlines(), 1) if line.strip() == text]


def test_split_and_serial_loops(tmp_path):
    split, assigns, privates, *_ = plan(tmp_path)
    loops = loop_lines("do k=1,n")
    first, reduction, exit_loop, ifelse, conditional = loops
    recurrence = loop_lines("do k=2,n")[0]
    shifted = loop_lines("do k=1,n-1")[0]
    # independent iterations, scalar assigned at the top of each: split, t broadcast from the last iteration
    assert first in split and privates[first] == ["t"]
    # scalar assigned in both branches: split, broadcast
    assert ifelse in split and privates[ifelse] == ["t"]
    # Breakage: a(k) = a(k-1) + ... split across lanes reads a(k-1) before another lane writes it.
    assert recurrence not in split
    # Breakage: s = s + a(k) split across lanes sums on each lane separately.
    assert reduction not in split
    # Breakage: EXIT on one lane would not stop the others.
    assert exit_loop not in split
    # Breakage: t assigned on some iterations only and read after the loop: the last writer is not the last lane.
    assert conditional not in split
    # Breakage: c(k) = a(k+1); a(k) = 0 split across lanes reads a(k+1) after its lane zeroed it.
    assert shifted not in split


def test_array_assignments(tmp_path):
    split, assigns, *_ = plan(tmp_path)
    assert LINES["w1(1:n) = c(1:n)"] in assigns
    # Breakage: an array assignment that reads the array it writes is left in its serial element order.
    assert LINES["w2(1:n) = w2(1:n)*2."] not in assigns


def test_emitted_split_loop_restores_serial_exit_state(tmp_path):
    *_, routine, emitter, result = plan(tmp_path)
    emitter.lane_plan = result
    code = emitter.routine_code()
    # the index takes its serial exit value and the private its last iteration's value, from the lane that ran it
    assert "k = mynn_lo0 + mynn_n0*mynn_st0;" in code
    assert "t = mynn_lane_bcast(t, mynn_src0);" in code
    assert "for (int mynn_it0 = lane_sub; mynn_it0 < mynn_n0; mynn_it0 += lane_width)" in code
    assert code.count("mynn_lane_sync();") >= 2 * len(result.loops) + 2 * len(result.elementwise)


def test_generated_module_carries_the_lane_plan():
    # Breakage: a regenerated backend without the plan would fall back to one thread per column (81 warps on a
    # 170-SM card for x1.2562).
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c942418 as edmf
    import generate_backend
    assert generate_backend.KERNEL_TILE_LINE in edmf.MODULE_CUDA
    assert edmf.MODULE_CUDA.count("mynn_lane_sync(); for (int mynn_it") > 150
    assert "def lanes_per_column(" in Path(edmf.__file__).read_text()
    # one kernel per compiled lane width, the generator's and the launcher's lists the same
    assert tuple(generate_backend.LANE_WIDTHS) == tuple(edmf.LANE_WIDTHS) and 1 in edmf.LANE_WIDTHS
    for width in edmf.LANE_WIDTHS:
        qualifier = 'MYNN_L4_REGS ' if width == 4 else ''
        assert f'extern "C" __global__ {qualifier}void rrfs_mynnedmf_run_l{width}(' in edmf.MODULE_CUDA


def test_lane_width_is_a_compile_time_constant():
    # Breakage: a run-time lane width made every automatic array's stride a run-time value; the kernel frame grew
    # from 2,640 B to 4,544 B (fast, sm_120), over the 4 KiB at which device_memory_release gives the local-memory
    # store back after every PBL phase (two device syncs a step).
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c942418 as edmf
    assert "template<int MYNN_LANES> struct MynnColumn {" in edmf.MODULE_CUDA
    assert "static constexpr int lane_width = MYNN_LANES;" in edmf.MODULE_CUDA
    assert "mynn_array<float, 1, mynn_tile>(arena," in edmf.MODULE_CUDA
    assert "result.stride[d]=count*TILE;" in edmf.ARRAY_SUPPORT


def test_arena_bound_uses_nested_frames_not_all_siblings(monkeypatch):
    # Both children reuse the same cursor. Summing siblings creates needless
    # batches; taking only the largest individual frame corrupts parent data.
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c942418 as edmf
    array = lambda n: {'kind': 'float', 'dimensions': [str(n)]}
    monkeypatch.setattr(edmf, 'WORKSPACE_FRAMES', {
        'mynnedmf_driver': {'arrays': [array(3)], 'calls': ['a', 'b']},
        'a': {'arrays': [array(5)], 'calls': ['c']},
        'b': {'arrays': [array(8)], 'calls': []},
        'c': {'arrays': [array(3)], 'calls': []},
    })
    args = dict(kts=1, kte=59, kme=60, nchem=0, ndvel=0)
    assert edmf.workspace_bytes(args) == 16 + max(24 + 16, 32)


def test_generated_frames_cover_every_translated_call_and_allocation():
    # A missing expression-function edge or scratch array would underallocate
    # the arena. Check the generated C++ itself, not just the Fortran metadata.
    import re
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c942418 as edmf
    text = edmf.MODULE_CUDA.split('template<int MYNN_LANES> __device__')[0]
    bodies = re.split(r'__device__ __\w+__ \w+ f_(\w+)\(', text)
    for name, body in zip(bodies[1::2], bodies[2::2]):
        frame = edmf.WORKSPACE_FRAMES[name]
        calls = set(re.findall(r'\bf_(\w+)\(', body))
        assert calls <= set(frame['calls'])
        assert body.count(' = mynn_array<') == len(frame['arrays'])


def test_arena_bound_keeps_optional_chemistry():
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c942418 as edmf
    args = dict(kts=1, kte=59, kme=60, nchem=0, ndvel=0)
    assert edmf.workspace_bytes(args) == 71528
    assert edmf.workspace_bytes({**args, 'nchem': 10, 'ndvel': 10}) > 71528


def test_dispatch_preserves_small_shape_and_strict_throughput(monkeypatch):
    # Occupancy alone rejects the measured fast W4 winner on a large tile.
    # Applying that fast choice to strict regresses its uncapped kernel.
    from types import ModuleType, SimpleNamespace
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c942418 as edmf
    cupy, cuda = ModuleType('cupy'), ModuleType('cupy.cuda')
    cupy.cuda = cuda
    cuda.Device = lambda: SimpleNamespace(attributes={'MultiProcessorCount': 170})
    cuda.driver = SimpleNamespace(occupancyMaxActiveBlocksPerMultiprocessor=lambda *args: 8)
    cuda.runtime = SimpleNamespace(is_hip=False)  # the backend selector reads it
    monkeypatch.setitem(sys.modules, 'cupy', cupy)
    monkeypatch.setitem(sys.modules, 'cupy.cuda', cuda)
    import woof.backend as engine_backend
    monkeypatch.setattr(engine_backend, "_selected", None)  # the selector memoizes the first cupy it served
    # (Recast WOOF) a fake CuPy opens no device: the engine backend's local-GPU ban (GPUWM_NO_LOCAL_GPU,
    # which the CPU suites set) guards real device contact, not this stub
    monkeypatch.setattr("woof.local_gpu.no_local_gpu", lambda: False)
    monkeypatch.delenv('WOOF_HEX_MYNNEDMF_LANES', raising=False)
    kernels = {w: SimpleNamespace(ptr=w) for w in edmf.LANE_WIDTHS}
    for mode, large_width in [('fast', 4), ('strict', 1)]:
        monkeypatch.setattr(edmf._hex_numerics, 'mode', lambda: mode)
        assert edmf.lanes_per_column(kernels, 2562) == 16
        assert edmf.lanes_per_column(kernels, 30016) == large_width
    monkeypatch.setenv('WOOF_HEX_MYNNEDMF_LANES', '4')
    assert edmf.lanes_per_column(kernels, 30016) == 4


@pytest.mark.parametrize("lane_width", [1, 4, 16])
@pytest.mark.parametrize("batch_columns,ncols", [(147, 89), (147, 311), (160, 482)])
def test_bounded_mynn_arena_preserves_slot_history(monkeypatch, lane_width, batch_columns, ncols):
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as edmf

    # Exercise partially populated tiles, several logical batches and the
    # final partial batch. Old slot values deliberately affect the result.
    stride = 8
    tile_columns = 32 // lane_width
    maximum_bytes = 2 * tile_columns * stride
    monkeypatch.setattr(edmf, "RESIDENT_ARENA_BYTES", maximum_bytes)
    result = np.full(ncols, -1, dtype=np.int32)

    def emulate(grid, block, args):
        first, count, workspace, workspace_stride, output = args
        assert grid == ((count * lane_width + 31) // 32,)
        assert block == (32,)
        assert workspace.nbytes == maximum_bytes
        words = workspace.view(np.int64)
        assert workspace_stride == stride
        for slot, column in enumerate(range(first, first + count)):
            assert output[column] == -1
            output[column] = words[slot]
            words[slot] = column + 1

    edmf._launch_arena_batches(np, emulate, (), result, ncols, batch_columns, lane_width, stride)
    expected = np.maximum(0, np.arange(ncols) - batch_columns + 1)
    np.testing.assert_array_equal(result, expected)


def _device(free, total):
    from types import SimpleNamespace
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as edmf
    return edmf.card_memory(SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (free, total)))))


def test_mynn_arena_with_room_launches_once_per_batch_as_073(monkeypatch):
    """THE REGRESSION THIS CATCHES (0.7.4-0.7.6): the 512 MiB bound on every call split each MYNN batch into about
    four launches (3 km hrrrv5 r480: 17.6 launches a step instead of 4.9, the kernel 48.2 ms a step instead of 35.4,
    the forecast 5.5-5.8 % slower than 0.7.3). On a card with room the whole batch arena is kept and each batch is one
    launch, as 0.7.3 launched it; the slot history (the words) is the same as the bounded launches'."""
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as edmf

    monkeypatch.delenv('WOOF_HEX_MYNNEDMF_RESIDENT_MB', raising=False)
    gib = 1 << 30
    stride, lane_width, batch_columns, ncols = 89_000, 4, 24_096, 120_315
    tile_columns = 32 // lane_width
    batch_bytes = (batch_columns + tile_columns - 1) // tile_columns * tile_columns * stride
    assert batch_bytes > edmf.RESIDENT_ARENA_BYTES
    resident = edmf.resident_arena_bytes(batch_bytes, _device(free=70 * gib, total=96 * gib))
    assert resident == batch_bytes
    launches = []

    def record(grid, block, args):
        launches.append((int(args[0]), int(args[1]), args[2].nbytes))

    class Host:
        uint8 = np.uint8

        @staticmethod
        def zeros(n, dtype):
            # the arena's size only: its words are checked by the slot-history test below
            return _Sized(n)

    class _Sized:
        def __init__(self, n):
            self.nbytes = n

        def fill(self, value):
            raise AssertionError('one slice per batch: the whole arena is never re-zeroed')

    edmf._launch_arena_batches(Host, record, (), None, ncols, batch_columns, lane_width, stride, resident)
    assert [(first, count) for first, count, _ in launches] == [
        (first, min(batch_columns, ncols - first)) for first in range(0, ncols, batch_columns)]
    assert {nbytes for *_, nbytes in launches} == {batch_bytes}


def test_mynn_arena_keeps_the_bound_on_a_full_card_and_obeys_the_switch(monkeypatch):
    """The 512 MiB bound stays where it saves memory: a card on which less than a quarter would stay free after the
    whole batch arena (ranks or members priced on the bounded peak). WOOF_HEX_MYNNEDMF_RESIDENT_MB sets it."""
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as edmf

    monkeypatch.delenv('WOOF_HEX_MYNNEDMF_RESIDENT_MB', raising=False)
    gib = 1 << 30
    batch = 2 * gib
    assert edmf.resident_arena_bytes(batch, _device(free=20 * gib, total=96 * gib)) == edmf.RESIDENT_ARENA_BYTES
    assert edmf.resident_arena_bytes(batch, _device(free=26 * gib, total=96 * gib)) == batch
    assert edmf.resident_arena_bytes(256 << 20, _device(free=1 * gib, total=96 * gib)) == 256 << 20
    assert edmf.resident_arena_bytes(batch, None) == edmf.RESIDENT_ARENA_BYTES  # no device query: the bound
    monkeypatch.setenv('WOOF_HEX_MYNNEDMF_RESIDENT_MB', '0')
    assert edmf.resident_arena_bytes(batch, _device(free=1 * gib, total=96 * gib)) == batch
    monkeypatch.setenv('WOOF_HEX_MYNNEDMF_RESIDENT_MB', '512')
    assert edmf.resident_arena_bytes(batch, _device(free=90 * gib, total=96 * gib)) == 512 << 20
    monkeypatch.setenv('WOOF_HEX_MYNNEDMF_RESIDENT_MB', '-1')
    with pytest.raises(ValueError, match='WOOF_HEX_MYNNEDMF_RESIDENT_MB'):
        edmf.resident_arena_bytes(batch, _device(free=90 * gib, total=96 * gib))


@pytest.mark.parametrize("lane_width", [1, 4, 16])
@pytest.mark.parametrize("batch_columns,ncols", [(147, 89), (147, 311), (160, 482)])
def test_whole_batch_arena_has_the_bounded_slot_history(lane_width, batch_columns, ncols):
    """Same words: the whole-arena launches give every slot the column sequence the bounded launches give it."""
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as edmf

    stride = 8
    tile_columns = 32 // lane_width

    def run(resident):
        result = np.full(ncols, -1, dtype=np.int32)

        def emulate(grid, block, args):
            first, count, workspace, workspace_stride, output = args
            words = workspace.view(np.int64)
            for slot, column in enumerate(range(first, first + count)):
                assert output[column] == -1
                output[column] = words[slot]
                words[slot] = column + 1

        edmf._launch_arena_batches(np, emulate, (), result, ncols, batch_columns, lane_width, stride, resident)
        return result

    whole = (min(ncols, batch_columns) + tile_columns - 1) // tile_columns * tile_columns * stride
    np.testing.assert_array_equal(run(whole), run(2 * tile_columns * stride))
    np.testing.assert_array_equal(run(whole), np.maximum(0, np.arange(ncols) - batch_columns + 1))


def test_batch_columns_read_the_callers_memory_reading(monkeypatch):
    """One device memory query a MYNN call: automatic_batch_columns takes the reading the call already holds."""
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as edmf

    monkeypatch.delenv("WOOF_HEX_MYNNEDMF_ARENA_MB", raising=False)
    monkeypatch.setattr(edmf, "card_memory", lambda cp=None: (_ for _ in ()).throw(AssertionError("queried again")))
    gib = 1 << 30
    assert edmf.automatic_batch_columns(120_315, 89_000, (70 * gib, 96 * gib)) == (2 * gib // 89_000) // 32 * 32
    assert edmf.automatic_batch_columns(120_315, 89_000, (4 * gib, 96 * gib)) == (gib // 89_000) // 32 * 32

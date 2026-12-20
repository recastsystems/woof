"""Run the packet kernel's own arithmetic with two legal block completion orders."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_throughput_independent_of_block_completion(tmp_path: Path):
    """A wide dynamic range exposes the two different roundings of (2**53 + 1) + 1."""
    from woof.hex import cuda_fullstep_lts_scalars as s

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler needed to replay the CUDA bodies")
    # One lane per block makes a block barrier a no-op. Use the actual kernel bodies,
    # with host loop order taking the place of the GPU scheduler.
    source = s._SOURCE
    code = r"""
#include <cmath>
#include <cstdio>
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__
#define __syncthreads()
struct Index { int x, y; };
static Index threadIdx{0,0}, blockDim{1,1}, blockIdx{0,0}, gridDim{3,1};
static void atomicAdd(double* slot, double value) { *slot += value; }
"""
    ordered = "void lts_commit_amount" in source
    code += source[source.index("#define LTS_LOOP"):source.index("\n\n", source.index("#define LTS_LOOP"))] + "\n"
    if ordered:
        code += s._AMOUNT_SOURCE
    a = source.index('extern "C" __global__ void lts_packet_capture')
    code += source[a:source.index("\n}", a) + 2]
    code += r"""
int main() {
    for (int reverse = 0; reverse <= 1; ++reverse) {
        int index[] = {0,1,2};
        double coef[] = {-1,-1,-1}, reg[3] = {}, reserve[3] = {}, amounts[3] = {};
        float hold[] = {9007199254740992.f,1.f,1.f}, residual[3] = {};
        for (int i = 0; i < 3; ++i) {
            blockIdx.x = reverse ? 2-i : i;
            lts_packet_capture(1,1,3,1,3,3,index,coef,index,hold,residual,reg,reserve,amounts);
        }
"""
    if ordered:
        code += """
        double totals[3] = {};
        blockIdx.x = 0;
        lts_commit_amount(3, 3, 0, amounts, totals);
        amounts[0] = totals[0];
"""
    code += r"""
        printf("%.17g %.17g %.17g %.17g\n", amounts[0], reg[0], reg[1], reg[2]);
    }
}
"""
    exe = tmp_path / "order"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", str(exe)], input=code, text=True, check=True)
    lines = subprocess.check_output([exe], text=True).splitlines()
    assert len(lines) == 2
    assert lines[0] == lines[1]
    assert [float(x) for x in lines[0].split()] == [2**53 + 2, 2**53, 1, 1]


@pytest.mark.skipif(os.environ.get("HEX_LTS_GPU_TESTS") != "1", reason="requires a CUDA lease")
def test_packet_capture_full_regional_shape():
    import cupy as cp
    import numpy as np
    from woof.hex import cuda_fullstep_lts_scalars as s
    from woof.hex.cuda_backend import require_cuda
    from woof.hex.cuda_backend.runtime import KernelCache

    cache = KernelCache(capability=require_cuda(min_compute=(12, 0)))
    kernel = s._scalar_kernel(cache, "lts_packet_capture")
    cells, levels, tracers = 51684, 55, 2
    shape = tracers, levels, cells
    index = cp.arange(cells, dtype=cp.int32)
    coef = -cp.ones(cells, dtype=cp.float64)
    hold = cp.ones(shape, dtype=cp.float32)
    hold[1] *= 0.5
    residual = cp.zeros_like(hold)
    amounts = cp.zeros(tracers * 3, dtype=cp.float64)
    for repeat in range(1, 4):
        reg = cp.zeros(shape, dtype=cp.float64)
        reserve = cp.ones_like(reg)
        kernel(((hold.size+255)//256,), (256,), (
            *map(np.int32, (tracers, levels, cells, 1, cells, cells)), index, coef, index,
            hold, residual, reg, reserve, amounts))
        assert bool(cp.all(reg == hold))
        assert bool(cp.all(reserve == 1.0 - hold))
        total = repeat * cells * levels
        np.testing.assert_array_equal(cp.asnumpy(amounts), [total, 0, 0, total / 2, 0, 0])


@pytest.mark.parametrize("name,index,width,channel", [
    ("lts_clamp_audit", -2, 1, 0), ("lts_packet_capture", -1, 3, 0),
    ("lts_donor_guard", -1, 3, 2), ("lts_guard_keep", -1, 3, 2),
    ("lts_reserve_cap", -1, 3, 1), ("lts_cap_keep", -1, 3, 1)])
def test_each_counter_uses_its_own_channel_and_stream(monkeypatch, name, index, width, channel):
    from types import SimpleNamespace
    import sys

    import numpy as np

    from woof.hex import cuda_fullstep_lts_scalars as s

    stream = SimpleNamespace(ptr=1)
    cuda = SimpleNamespace(get_current_stream=lambda: stream, runtime=SimpleNamespace(getDevice=lambda: 0))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda, empty=np.empty, float64=np.float64))
    target = np.zeros(2 * width)
    partials = []
    groups = 2 if channel == 2 else 110

    def raw_kernel(which, source, module_key):
        def record(grid, block, args):
            if which == name:
                assert grid == (groups, 2) and block == (256,)
                assert args[index] is not target
                partials.append(args[index])
            else:
                assert which == "lts_commit_amount"
                assert grid == (2,) and block == (1,)
                assert args[:3] == (groups, width, channel)
                assert args[3] is partials[-1] and args[4] is target
        return record

    kernel = s._scalar_kernel(SimpleNamespace(raw_kernel=raw_kernel), name)
    args = (2, 55, 512, target) + ((None,) if index == -2 else ())
    for ptr in (1, 2, 1):
        stream.ptr = ptr
        kernel((1,), (256,), args)
    assert partials[0] is partials[2] and partials[0] is not partials[1]


def test_ordered_scalar_modules_match_wheel_inventory(tmp_path: Path):
    """The wheel and both launchers must name the same source for sums and updates."""
    from woof.hex import cuda_fullstep_lts_multi as multi
    from woof.hex import cuda_fullstep_lts_scalars as scalars
    from woof.hex.cuda_backend.aot_build import inventory

    for mod in (scalars, multi):
        shutil.copyfile(mod.__file__, tmp_path / Path(mod.__file__).name)
    rows = inventory(tmp_path, numerics="strict", catalogs=False)
    declared = {row.get("module_key"): row["source"] for row in rows}

    class Cache:
        def raw_kernel(self, name, source, *, module_key):
            assert declared[module_key] == source
            calls.append((module_key, name))

    for mod, load, fn in ((scalars, scalars._scalar_kernel, "lts_packet_capture"),
                          (multi, multi._multi_kernel, "lts_guard_keep")):
        calls = []
        load(Cache(), fn)
        key = mod.__name__.replace("woof.hex.", "hexcore.")   # (WOOF) kernel module keys keep the engine's spelling
        assert calls == [(key, fn), (key, "lts_commit_amount")]

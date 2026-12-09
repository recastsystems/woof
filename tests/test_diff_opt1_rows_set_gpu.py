"""The writing diff_opt=1 kernels store the words zero + wrf_diff_opt1_horizontal gives.

The breakage this prevents: default-numerics coordinate mixing no longer zeroes
its carrying rows; wrf_diff_opt1_horizontal_set and wrf_diff_opt1_scalars_set
write every cell instead.  A cell they skipped would keep the previous step's
tendency, and a reordered coefficient would move every mixed field.  Each is run
against a zeroed buffer plus the adding kernel, on NaN-filled outputs, and every
word is compared.
"""
import numpy as np
import pytest

from conftest import requires_gpu


def _common(nz, ny, nx, seed):
    import cupy as cp
    rng = np.random.default_rng(seed)
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    msft = 1.0 + 0.05 * rng.random((ny, nx))
    return dict(
        km=f(50 + 400 * rng.random((nz, ny, nx))),
        mu=f(8.5e4 + 3e3 * rng.random((ny, nx))),
        c1=f(np.linspace(1.0, 0.1, nz + 1)), c2=f(np.linspace(0.0, 5e3, nz + 1)),
        base=f(280 + rng.standard_normal((nz, ny, nx))),
        msft=f(msft), msfu=f(1.0 + 0.05 * rng.random((ny, nx + 1))),
        msfv=f(1.0 + 0.05 * rng.random((ny + 1, nx))), rng=rng, f=f)


def _stock(field, c, stag, bx, by, perturb, nz, ny, nx):
    import cupy as cp
    from woof.core.kernels import get_kernel
    nlev, nys, nxs = field.shape
    out = cp.zeros(field.shape, cp.float32)
    get_kernel("diff_opt1", "wrf_diff_opt1_horizontal", (nz, ny, nx))(
        ((nxs + 127) // 128, nys, nlev), (128, 1, 1),
        (field, c["km"], c["mu"], c["c1"], c["c2"], c["base"], c["msft"], c["msfu"], c["msfv"],
         np.float32(1 / 3000.0), np.float32(1 / 3000.0), out, np.int32(nz), np.int32(ny),
         np.int32(nx), np.int32(stag), np.int32(bx), np.int32(by), np.int32(perturb)))
    return cp.asnumpy(out).view(np.uint32)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("stag", [0, 1, 2, 3])
@pytest.mark.parametrize("bx,by", [(1, 1), (0, 0), (0, 1)])
@pytest.mark.parametrize("perturb", [0, 1])
def test_row_set_is_zero_plus_the_adding_kernel(stag, bx, by, perturb):
    import cupy as cp
    from woof.core.kernels import get_kernel
    nz, ny, nx = 9, 23, 41
    c = _common(nz, ny, nx, 3 + stag)
    shape = (nz + (stag == 3), ny + (stag == 2), nx + (stag == 1))
    field = c["f"](280 + 3 * c["rng"].standard_normal(shape))
    out = cp.full(shape, np.nan, cp.float32)
    get_kernel("diff_opt1", "wrf_diff_opt1_horizontal_set")(
        ((shape[2] + 31) // 32, (shape[1] + 7) // 8, shape[0]), (32, 8, 1),
        (field, c["km"], c["mu"], c["c1"], c["c2"], c["base"], c["msft"], c["msfu"], c["msfv"],
         np.float32(1 / 3000.0), np.float32(1 / 3000.0), out, np.int32(nz), np.int32(ny),
         np.int32(nx), np.int32(stag), np.int32(bx), np.int32(by), np.int32(perturb)))
    np.testing.assert_array_equal(cp.asnumpy(out).view(np.uint32),
                                  _stock(field, c, stag, bx, by, perturb, nz, ny, nx))


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("nrows", [1, 3, 8])
@pytest.mark.parametrize("bx,by", [(1, 1), (0, 0)])
def test_scalar_rows_launch_writes_each_rows_words(nrows, bx, by):
    import cupy as cp
    from woof.core.kernels import get_kernel
    nz, ny, nx = 9, 23, 41
    c = _common(nz, ny, nx, 11 + nrows)
    fields = [c["f"](1e-3 * c["rng"].random((nz, ny, nx))) for _ in range(nrows)]
    outs = [cp.full((nz, ny, nx), np.nan, cp.float32) for _ in range(nrows)]
    pairs = [a for pair in zip(fields, outs) for a in pair]
    pairs += [fields[0], outs[0]] * (8 - nrows)
    get_kernel("diff_opt1", "wrf_diff_opt1_scalars_set")(
        ((nx + 31) // 32, (ny + 7) // 8, nz), (32, 8, 1),
        (*pairs, np.int32(nrows), c["km"], c["mu"], c["c1"], c["c2"], c["msft"], c["msfu"],
         c["msfv"], np.float32(1 / 3000.0), np.float32(1 / 3000.0), np.int32(nz), np.int32(ny),
         np.int32(nx), np.int32(bx), np.int32(by)))
    for row, (field, out) in enumerate(zip(fields, outs)):
        np.testing.assert_array_equal(cp.asnumpy(out).view(np.uint32),
                                      _stock(field, c, 0, bx, by, 0, nz, ny, nx), err_msg=f"row {row}")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("nrows", [9, 12, 17])
def test_more_than_eight_scalar_rows_are_chunked_and_padded(nrows, monkeypatch):
    """dycore._coordinate_rows_set with more plain scalar rows than one launch takes: the
    second (and third) launch and the padding of the last chunk write each row's own words.
    The breakage this prevents: a chunk boundary or a pad row that drops, repeats or
    overwrites a row; mp_physics = 8 has exactly eight rows, so no forecast case at home
    reaches the second launch."""
    import cupy as cp
    from types import SimpleNamespace
    from woof.core import dycore
    nz, ny, nx = 9, 23, 41
    c = _common(nz, ny, nx, 40 + nrows)
    for bx, by in ((1, 1), (0, 0)):
        monkeypatch.setattr(dycore, "_boundary_x", lambda cfg, bx=bx: bool(bx))
        monkeypatch.setattr(dycore, "_boundary_y", lambda cfg, by=by: bool(by))
        scratch = {}

        def take(shape, slot):
            if slot not in scratch:
                scratch[slot] = cp.full(shape, np.nan, cp.float32)
            return scratch[slot]

        state = SimpleNamespace(c1h=c["c1"], c2h=c["c2"], msft=c["msft"], msfu=c["msfu"],
                                msfv=c["msfv"], scratch=take)
        cfg = SimpleNamespace(dx=3000.0, dy=3000.0)
        fields = [c["f"](1e-3 * c["rng"].random((nz, ny, nx))) for _ in range(nrows)]
        specs = [(f, None, None, state.c1h, state.c2h, f"row_{i}", "")
                 for i, f in enumerate(fields)]
        dycore._coordinate_rows_set(state, cfg, c["km"], c["km"], specs, c["mu"], None, None)
        for i, f in enumerate(fields):
            np.testing.assert_array_equal(cp.asnumpy(scratch[f"row_{i}"]).view(np.uint32),
                                          _stock(f, c, 0, bx, by, 0, nz, ny, nx),
                                          err_msg=f"row {i} of {nrows}, boundary {bx}{by}")


def test_rows_overwrite_only_on_the_default_diff_opt1_route(monkeypatch):
    import dataclasses
    from types import SimpleNamespace
    from woof.core import dycore

    @dataclasses.dataclass(frozen=True)
    class Cfg:
        diff_opt: int = 1
        km_opt: int = 4
    base = Cfg()
    monkeypatch.setattr(dycore, "wrf_mixing_package_active", lambda cfg: True)
    assert dycore.coordinate_rows_overwrite(base)
    assert not dycore.coordinate_rows_overwrite(dataclasses.replace(base, diff_opt=2))
    assert not dycore.coordinate_rows_overwrite(dataclasses.replace(base, km_opt=5))
    monkeypatch.setattr(dycore, "WRF_EXACT", True)
    assert not dycore.coordinate_rows_overwrite(base)

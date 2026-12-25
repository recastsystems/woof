"""woof.hex.init_gpu on a card: both kernel files compile from the installed package and the batch runs.

THE BREAKAGE THIS PREVENTS: the init kernels are .cu files beside the module, not Python strings, so a wheel that
left them out, or an engine whose float maths headers moved, would fail only on the first member init of a cycle.
This compiles horizontal.cu and physics.cu (with the engine's binary32 libm headers) the way the module does, and
runs the horizontal batch on a tiny synthetic member.  The all-field identity against ``rw_mpas_init`` is the
per-case gate named in ``woof.hex.init_gpu``; this file does not claim it.
"""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from woof.hex import init_gpu  # noqa: E402
from woof.hex.init_gpu import physics  # noqa: E402


def _record(stream, payload: bytes) -> None:
    stream.write(struct.pack(">I", len(payload)) + payload + struct.pack(">I", len(payload)))


def _met(path: Path, slabs) -> Path:
    with path.open("wb") as stream:
        for field, level, values in slabs:
            ny, nx = values.shape
            _record(stream, struct.pack(">i", 5))
            header = bytearray(156)
            header[60:69] = field.ljust(9).encode()
            header[140:] = struct.pack(">fiii", level, nx, ny, 0)
            _record(stream, bytes(header))
            # a global 1-degree latitude/longitude grid starting at the south pole
            _record(stream, b"\0" * 8 + struct.pack(">5f", -90.0, 0.0, 1.0, 1.0, 6371.0))
            _record(stream, struct.pack(">i", 0))
            _record(stream, values.astype(">f4").tobytes())
    return path


def test_both_kernel_files_compile_with_strict_arithmetic():
    kernels = init_gpu.Kernels()
    assert kernels.module() is not None
    assert "--fmad=false" in kernels.options and "--ftz=false" in kernels.options
    kernel_dir = physics.engine_kernel_root() / "woof" / "core" / "kernels"
    headers = [(kernel_dir / name).read_text() for name in ("glibc_flt32.cuh", "glibc_trig_flt32.cuh")]
    source = Path(physics.__file__).with_name("physics.cu").read_text()
    module = kernels.compile("\n".join(headers) + "\n" + source)
    for name in ("vertical_cells", "vertical_edges", "dynamics_cells", "w_cells", "soil_cells"):
        assert module.get_function(name) is not None


def test_a_uniform_member_interpolates_to_its_own_values(tmp_path):
    ny, nx = 181, 360
    land = np.ones((ny, nx), "f4")
    slabs = [("LANDSEA", 200100.0, land)]
    for level, t in ((200100.0, 290.0), (85000.0, 280.0)):
        for field, value in (("TT", t), ("RH", 50.0), ("GHT", 1500.0 if level != 200100.0 else 0.0),
                             ("UU", 5.0), ("VV", -3.0)):
            slabs.append((field, level, np.full((ny, nx), value, "f4")))
    for field, value in (("PSFC", 100000.0), ("PMSL", 101000.0), ("SOILHGT", 0.0), ("SKINTEMP", 291.0),
                         ("SNOW", 0.0), ("SEAICE", 0.0)):
        slabs.append((field, 200100.0, np.full((ny, nx), value, "f4")))
    for name in ("ST000010", "ST010040", "ST040100", "ST100200"):
        slabs.append((name, 200100.0, np.full((ny, nx), 285.0, "f4")))
    for name in ("SM000010", "SM010040", "SM040100", "SM100200"):
        slabs.append((name, 200100.0, np.full((ny, nx), 0.25, "f4")))
    member = init_gpu.read_met(_met(tmp_path / "MET", slabs))
    rng = np.random.default_rng(7)
    nc, ne = 64, 96
    mesh = {"latCell": rng.uniform(-1.4, 1.4, nc).astype("f4"), "lonCell": rng.uniform(0, 6.28, nc).astype("f4"),
            "latEdge": rng.uniform(-1.4, 1.4, ne).astype("f4"), "lonEdge": rng.uniform(0, 6.28, ne).astype("f4"),
            "landmask": np.ones(nc, "i4")}
    kernels = init_gpu.Kernels()
    result, receipt = init_gpu.horizontal_batch(kernels, [member, member], mesh, nfg=2, nsoil=4)
    t = cp.asnumpy(result["t"])
    assert t.shape == (2, nc, 2) and np.array_equal(t[0], t[1]), "two identical members give identical fields"
    assert np.allclose(t[0, :, 0], 290.0, rtol=0, atol=1e-3) and np.allclose(t[0, :, 1], 280.0, rtol=0, atol=1e-3)
    assert np.allclose(cp.asnumpy(result["u"])[0, :, 1], 5.0, rtol=0, atol=1e-4)
    assert np.allclose(cp.asnumpy(result["st"])[0], 285.0, rtol=0, atol=1e-3)
    assert np.allclose(cp.asnumpy(result["sm"])[0], 0.25, rtol=0, atol=1e-5)
    assert receipt["members"] == 2


def test_an_outer_edge_takes_its_one_cell_and_never_the_first_cell_of_the_file():
    """The stored 0 of an outer edge's cellsOnEdge was read as cell 1: the edge wind came from a height averaged with
    a cell anywhere in the mesh (8.9 m/s off on a 3 km Alps start). MPAS gives the one cell's own wind."""
    kernels = init_gpu.Kernels()
    kernel_dir = physics.engine_kernel_root() / "woof" / "core" / "kernels"
    headers = [(kernel_dir / name).read_text() for name in ("glibc_flt32.cuh", "glibc_trig_flt32.cuh")]
    source = Path(physics.__file__).with_name("physics.cu").read_text()
    launch = kernels.compile("\n".join(headers) + "\n" + source).get_function("vertical_edges")
    levels = np.array([100000.0, 85000.0, 70000.0, 50000.0, 200100.0], "f4")
    heights = np.tile(np.array([100.0, 1500.0, 3000.0, 5500.0, 0.0], "f4"), (2, 1))
    edges = np.array([[2, 2], [2, 0], [0, 2]], "i4")
    wind = np.tile(np.array([1.0, 15.0, 30.0, 55.0, 0.0], "f4"), (3, 1))
    I = np.int32
    for first in (0.0, 2500.0):
        ground = np.stack([h + 400.0 * np.arange(5) for h in (first, 200.0)]).astype("f4")
        out, error = cp.zeros((3, 4), "f4"), cp.zeros(1, "i4")
        launch((1, 1, 1), (64, 1, 1), (cp.asarray(wind), cp.zeros((3, 5), "f4"), cp.asarray(heights), cp.asarray(levels),
               cp.zeros(3, "f4"), cp.asarray(edges), cp.asarray(ground), I(2), I(3), I(1), I(5), I(5), I(4), out, error))
        got = out.get()
        np.testing.assert_allclose(got, np.tile(got[0], (3, 1)), atol=1e-4)
        assert abs(got[0, 0] - 4.0) < 1e-4 and int(error[0]) == 0


def test_the_updraught_of_the_start_follows_the_ground_as_the_host_program_s_does():
    """Over a slope of 40 m between two cells the original's updraught had the wrong sign: the forecast's first step sent
    twice the wind's own flow through every level. The other arm is rw_mpas_init's original, word for word."""
    kernels = init_gpu.Kernels()
    kernel_dir = physics.engine_kernel_root() / "woof" / "core" / "kernels"
    headers = [(kernel_dir / name).read_text() for name in ("glibc_flt32.cuh", "glibc_trig_flt32.cuh")]
    source = Path(physics.__file__).with_name("physics.cu").read_text()
    launch = kernels.compile("\n".join(headers) + "\n" + source).get_function("w_cells")
    nz, F, I = 4, np.float32, np.int32
    zb, zb3 = np.array([0, 40, 30, 20, 0], "f4"), np.array([0, 4, 3, 2, 0], "f4")
    rho = np.array([[1.2, 1.1, 1.0, 0.9], [1.1, 1.05, 0.95, 0.85]], "f4")
    zz, fzm, fzp = np.full((2, nz), 0.9, "f4"), np.full(nz, 0.6, "f4"), np.full(nz, 0.4, "f4")
    for blow in (10.0, -10.0):
        def w(along):
            out = cp.full((2, nz + 1), 9.0, "f4")
            launch((1, 1, 1), (128, 1, 1), (cp.full((1, nz), blow, "f4"), cp.asarray(rho), cp.asarray(zz), cp.asarray(fzm),
                   cp.asarray(fzp), cp.asarray(np.tile(zb, 2)), cp.asarray(np.tile(zb3, 2)), cp.asarray(np.array([[1, 2]], "i4")),
                   cp.asarray(np.array([1, 1], "i4")), cp.asarray(np.array([[1], [1]], "i4")), I(2), I(1), I(1), I(nz), I(1), I(3),
                   F(0.25), I(along), out))
            return out.get()
        ru = blow * rho.mean(0)
        flux = np.array([0.0, *(0.6 * ru[1:] + 0.4 * ru[:-1]), 0.0])
        slope = (zb + np.sign(blow) * 0.25 * zb3) * flux
        dense = np.array([[1.0, *(0.6 * r[1:] + 0.4 * r[:-1]), 1.0] for r in rho])
        np.testing.assert_allclose(w(1), np.stack([slope, -slope]) / dense, rtol=1e-5)
        old = -0.9 * (zb - np.sign(blow) * 0.25 * zb3) * flux
        np.testing.assert_allclose(w(0), np.stack([old, -old]) / dense, rtol=1e-5)

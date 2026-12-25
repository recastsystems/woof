"""Every cell's echo is read with its own graupel, from the forecast at both ends of the window. Runs without a card.

Breakage prevented: one kind for the region. On 21 May 2024 in Iowa hail-free pellets were most of the graupel, and the
hail cores among them read 11 to 12 dB too weak (area over 40 dBZ at 5 km: 951 km2 for the forecast's 2,692)."""
from types import SimpleNamespace

import netCDF4 as nc
import numpy as np
import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fast import tempo_refl_gpu as T  # noqa: E402
from woof_rda.engines.fourdvar import obs_and_b_gpu as O  # noqa: E402

NC, NZ = 400, 6
LIGHT, HAIL, NONE = slice(0, 300), slice(300, 340), slice(340, 400)


def _file(path, shift=0):
    """300 columns of light graupel, 40 of dense graupel in large stones; ``shift`` moves the dense ones on."""
    q, size, dense = np.zeros((NC, NZ)), np.full((NC, NZ), 1.0e-3), np.full((NC, NZ), 300.0)
    q[LIGHT] = 1.0e-3
    core = slice(HAIL.start + shift, HAIL.stop + shift)
    q[core], size[core], dense[core] = 4.0e-3, 5.0e-3, 800.0
    f = dict(qg=q, ng=q * (3.672 / size) ** 3 / (np.pi * dense), volg=q / dense, rho=np.full(q.shape, 0.8), theta=np.full(q.shape, 300.0),
             qv=np.full(q.shape, 2.0e-3), qr=np.zeros(q.shape), nr=np.zeros(q.shape), qc=np.zeros(q.shape))
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", 1); ds.createDimension("nCells", NC); ds.createDimension("nVertLevels", NZ)
        for k, a in f.items():
            ds.createVariable(k, "f8", ("Time", "nCells", "nVertLevels"))[0] = a
    return path, f


def _echo_factor(q, n0, density, hail, rho=0.8):
    """Sixth moment of graupel and hail (mm6/m3), from the size laws."""
    r = q * (1.0 - hail) * rho
    lam = (np.pi * density * n0 / r) ** 0.25
    rh = max(q * hail * rho, 1.0e-15)
    n0h = np.clip(10.0 ** (3.0 + 2.0 / 7.0 * (np.log10(rh) + 8.0)), 1.0e2, 1.0e6)
    lamh = (np.pi * 800.0 * n0h / rh) ** 0.25
    return 720.0e18 * (density * r / lam ** 3 + 800.0 * rh / lamh ** 3) / np.pi / 900.0 ** 2


@pytest.fixture()
def files(tmp_path):
    return _file(tmp_path / "start.nc"), _file(tmp_path / "end.nc", shift=20)


def test_a_hail_core_among_light_graupel_keeps_its_echo(files):
    (start, f), (end, _) = files
    kinds = T.particle_kinds_of_files(start, end)[0]
    share = T.forecast_hail_share(*(f[k] for k in ("qg", "ng")), f["volg"] * T.file_volume_litres(), f["rho"], f["qr"], f["qc"],
                                  f["qv"], np.full(f["qg"].shape, 265.0), np.full(f["qg"].shape, 6.0e4))
    c = HAIL.start, 0
    assert share[c] > 0.2 and kinds.hail[c] == pytest.approx(share[c], abs=0.02)
    q, n, v = T.graupel_beside_hail(f["qg"], f["ng"], f["volg"] * 1000.0, f["rho"], share)
    lam = np.cbrt(np.pi * 800.0 * n[c] / q[c])
    true = _echo_factor(f["qg"][c], q[c] * 0.8 * lam ** 4 / (np.pi * 800.0), 800.0, share[c])
    own = _echo_factor(f["qg"][c], *(float(a[c]) for a in kinds[1:]))
    region = _echo_factor(f["qg"][c], *T.graupel_closure_of_file(start))
    assert abs(10.0 * np.log10(own / true)) < 0.3
    assert 10.0 * np.log10(region / true) < -8.0                                   # what one kind for the region gave
    assert np.all(kinds.hail[LIGHT] == 0.0) and np.all(kinds.density[LIGHT] == 300.0)


def test_a_cell_takes_the_other_ends_graupel_before_the_regions(files):
    (start, _), (end, _) = files
    first, last = T.particle_kinds_of_files(start, end)
    came, left = (slice(340, 360), slice(300, 320))                                  # the core moved on by 20 columns
    assert np.all(first.density[came] == 800.0) and np.all(last.density[left] == 800.0)
    empty = slice(360, 400)
    np.testing.assert_allclose(first.density[empty], T.graupel_closure_of_file(start).density)


def test_each_slot_is_read_with_the_nearer_end(files, monkeypatch):
    (start, f), (end, _) = files
    monkeypatch.setattr(O, "cp", np)
    model = SimpleNamespace(echo_kinds=T.particle_kinds_of_files(start, end))
    kinds = O.EchoKinds(model, f["qr"], f["nr"], f["qg"], f["rho"])
    for step, i in ((0, 0), (25, 0), (50, 1), (75, 1)):
        np.testing.assert_array_equal(kinds.at(step, 75)["rhog_cnz"], model.echo_kinds[i].density)
    plain = O.EchoKinds(SimpleNamespace(graupel_closure=T.GraupelClosure(2.0e6, 400.0, 0.2)), f["qr"], f["nr"], f["qg"], f["rho"])
    assert np.all(plain.at(75, 75)["rhog_cnz"] == 400.0) and np.all(plain.at(75, 75)["hail_cnz"] == np.float32(0.2))


def test_a_file_without_graupel_numbers_gives_none(tmp_path):
    path = tmp_path / "bare.nc"
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", 1)
    assert T.particle_kinds_of_files(path, path) is None

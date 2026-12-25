"""City emissions (EDGAR) reach a chemistry run."""

import hashlib
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import chem_inventory_frames as inventory
from woof import chem_table, data_store_fetch


def _row():
    return chem_table.catalog().sources["edgar-v81"]


def test_edgar_is_fetched_by_the_run_s_own_chemistry_step():
    row = _row()
    assert inventory.is_inventory(row) and data_store_fetch.is_listed_emission(row)
    assert not inventory.is_inventory(chem_table.catalog().sources["rave-3km"])
    assert all(spec["selector"]["url"].endswith(spec["selector"]["archive"])
               for spec in row.variables.values())


def _pinned(tmp_path, monkeypatch, body=b"flux"):
    """A one-field inventory whose archive is ours, and the calls it gets."""
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("x.nc", body)
    data = archive.read_bytes()
    row = SimpleNamespace(name="inv", variables={"so2": {"selector": {
        "url": "https://example.invalid/x.zip", "archive": "x.zip", "member": "x.nc",
        "archive_sha256": hashlib.sha256(data).hexdigest(), "archive_bytes": len(data)}}})
    asked = []

    def download(url, dest, *, magic, **_):
        asked.append(url)
        dest.write_bytes(data)
        return {"name": dest.name, "bytes": len(data), "url": url,
                "sha256": hashlib.sha256(data).hexdigest()}

    monkeypatch.setattr("woof.fetch_routes._download_object", download)
    return row, asked


def test_an_archive_is_downloaded_once_and_named(tmp_path, monkeypatch):
    row, asked = _pinned(tmp_path, monkeypatch)
    said = []
    path = inventory.fetch(row, cache=tmp_path / "c", progress=said.append)["so2"]
    assert path.read_bytes() == b"flux" and len(asked) == len(said) == 1 and "inv so2" in said[0]
    assert inventory.fetch(row, cache=tmp_path / "c")["so2"] == path and len(asked) == 1
    path.write_bytes(b"other")      # a damaged copy is fetched again
    assert inventory.fetch(row, cache=tmp_path / "c")["so2"].read_bytes() == b"flux"
    assert len(asked) == 2
    assert json.loads(path.with_suffix(".nc.receipt.json").read_text())["url"] == asked[0]


def test_a_changed_archive_is_not_used(tmp_path, monkeypatch):
    row, _asked = _pinned(tmp_path, monkeypatch)
    row.variables["so2"]["selector"]["archive_sha256"] = "0" * 64
    with pytest.raises(inventory.InventoryError, match="publisher changed"):
        inventory.fetch(row, cache=tmp_path / "c", progress=lambda _text: None)
    assert not (tmp_path / "c" / "x.nc").exists()


def _grid(dx_deg, nj, ni, lat0=40.0, lon0=-83.0):
    lat = lat0 + dx_deg * (np.arange(nj) - (nj - 1) / 2)
    lon = (lon0 + dx_deg * (np.arange(ni) - (ni - 1) / 2) + 180) % 360 - 180
    return np.broadcast_to(lat[:, None], (nj, ni)), np.broadcast_to(lon, (nj, ni))


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("dx_deg,parts,lon0", ((0.02, 1, -83.0), (0.1, 5, -83.0), (0.3, 12, 180.0)))
def test_the_emitted_mass_is_the_inventory_s(dx_deg, parts, lon0):
    """One city cell emits the same total on a finer and on a coarser grid."""
    row = _row()
    flux = np.zeros((1800, 3600), np.float32)
    # The inventory cell just east of lon0 and just north of 40 N.
    flux[1300, int((lon0 + 180) * 10) % 3600] = 1e-6
    # Off the inventory's own cell edges, as a real grid is: a model cell
    # centred exactly on an edge belongs to either side by rounding alone.
    lat, lon = _grid(dx_deg, 61, 61, lat0=40.0037, lon0=lon0 + 0.0041)
    out = inventory.cell_mean(flux, row, lat, lon, parts).get()
    assert out.dtype == np.float32 and (out >= 0).all()
    np.testing.assert_allclose(out.sum() * dx_deg**2, 1e-6 * 0.1**2, rtol=0.05)
    peak = np.unravel_index(out.argmax(), out.shape)
    assert 0 <= lat[peak] - 40.0 <= 0.15 and 0 <= (lon[peak] - lon0) % 360 <= 0.15


@pytest.mark.gpu
@requires_gpu
def test_a_step_adds_the_inventory_to_its_rows(monkeypatch):
    import cupy as cp
    from woof.core import chem_inventory

    table = chem_table.load(SimpleNamespace(chem_sets="gocart_primary", chem_sources="edgar-v81",
                                            cu_physics=0, chem_conv_tr=1))
    monkeypatch.setattr(inventory, "fetch", lambda row, *, cache=None, fields=None: {fields[0]: fields[0]})
    monkeypatch.setattr(inventory, "read",
                        lambda row, field, path: np.full((1800, 3600), 1e-9, np.float32))
    lat, lon = _grid(0.1, 6, 7)
    shape = (4, 6, 7)
    met = {"xlat": lat, "xlong": lon, "rho": np.full(shape, 1.2, np.float32),
           "alt": np.full(shape, 0.8, np.float32), "dz8w": np.full(shape, 40, np.float32)}
    met = {name: cp.asarray(value.copy()) for name, value in met.items()}
    fields = {}
    ctx = SimpleNamespace(
        table=table, frames=None, met=met.__getitem__, clock=SimpleNamespace(curr_secs=0.0),
        # A forecast's RunConfig names no start_time: the annual mean needs none.
        cfg=SimpleNamespace(dx=11000.0),
        state=SimpleNamespace(chem=SimpleNamespace(), msft=cp.ones((6, 7), cp.float32)),
        field=lambda row: fields.setdefault(row.name, cp.zeros(shape, cp.float32)))
    chem_inventory.init(ctx)
    chem_inventory.step(ctx, 60.0, 0)
    soot = fields["bc1"].get()
    # alt * dt / dz8w * 1 ug m-2 s-1, in the lowest level only.
    np.testing.assert_allclose(soot[0], 0.8 * 60 / 40 * 1.0, rtol=1e-5)
    assert not soot[1:].any()

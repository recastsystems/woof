"""A fresh install's first forecast does not download WRF's classic Thompson tables it never reads.

freezeH2O.dat and qr_acr_qg_V4.dat (315 MiB) are read only by WRF 4.6.1's own Thompson
(``thompson_version = "wrf_461"``).  Every ``woof go`` run's authority stage asked for them
whenever ``mp_physics = 28``, so the default mp=28 suites, which read the WRF 3.9 fork's set,
downloaded them first.  A run that does read them, in fast numerics, gets them made on the card
in seconds, held to the card's own pins; a strict run still downloads WRF's.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from conftest import requires_gpu
from woof import numerics, physics_compat, table_assets
from woof.core import thompson_contract
from woof.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS
from woof.core.thompson_contract import (
    CARD_TABLE_SET_ID, CLASSIC_TABLE_ASSETS, TABLE_SET_ID, TableAsset, classic_identity)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("version, wanted", [
    ("wrf_39_noaa", [*AEROSOL_TABLE_ASSETS]),                          # HRRR's, the mp=28 suites' default
    (None, [*CLASSIC_TABLE_ASSETS, *AEROSOL_TABLE_ASSETS]),          # unset: WRF 4.6.1's own
])
def test_the_authority_stage_asks_for_the_classic_set_only_where_it_is_read(
        tmp_path, monkeypatch, version, wanted):
    import re

    import woof.prepared_single_domain_forecast as forecast

    text = (ROOT / "configs/hrrr_v4_vertical_order5.toml").read_text(encoding="utf-8")
    if version:
        text, count = re.subn(r"(?m)^mp_physics = 28$",
                              f'mp_physics = 28\nthompson_version = "{version}"', text)
        assert count == 1
    base = tmp_path / "base.toml"
    base.write_text(text, encoding="utf-8")
    asked = []
    monkeypatch.setattr(forecast, "require_thompson_tables",
                        lambda assets=CLASSIC_TABLE_ASSETS, **_: asked.append(list(assets)) or tmp_path)
    forecast.materialize_named_source_authorities(
        source="gfs", base_experiment_config=base,
        base_wps_namelist=ROOT / "configs/gfs_wrf_direct_proof.namelist.wps",
        physics_profile=None, output_directory=tmp_path / "authority")
    assert asked == [wanted]


@pytest.fixture
def fresh_machine(tmp_path, monkeypatch):
    """No WRF tables anywhere, fast numerics, and a stand-in card that writes four small files."""
    home, packaged = tmp_path / "home", tmp_path / "packaged"
    packaged.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(physics_compat, "packaged_thompson_table_root", lambda: packaged)
    monkeypatch.delenv(physics_compat.THOMPSON_TABLE_ROOT_ENV, raising=False)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setenv(numerics.ENV, "fast")
    monkeypatch.setattr(numerics, "_mode", None)
    content = {asset.filename: f"card {asset.filename}".encode() for asset in CLASSIC_TABLE_ASSETS}
    card = tuple(TableAsset(name, len(data), hashlib.sha256(data).hexdigest())
                 for name, data in content.items())
    monkeypatch.setattr(thompson_contract, "CARD_TABLE_ASSETS", card)
    builds = []

    def build(name, folder):
        builds.append(name)
        Path(folder).mkdir(parents=True, exist_ok=True)
        for filename, data in content.items():
            (Path(folder) / filename).write_bytes(data)
        return None

    monkeypatch.setattr("woof.table_kernels.build_in_child", build)
    downloads = []
    monkeypatch.setattr(table_assets, "stage_classic_tables",
                        lambda args: downloads.append(args) or 2)
    return home, packaged, card, builds, downloads


def test_a_fast_run_gets_the_classic_set_made_on_the_card(fresh_machine):
    home, _, card, builds, downloads = fresh_machine
    root = Path(table_assets.require_thompson_tables())
    assert root == physics_compat.card_thompson_table_root()
    assert root.parent.parent.parent == home
    assert builds == ["wrf_461"] and downloads == []
    assert classic_identity(root) == (card, CARD_TABLE_SET_ID)
    # Every reader of the classic set checks the card's pins there.
    assert thompson_contract.validate_table_assets(root) == card
    assert thompson_contract.read_validated_table_asset(root, CLASSIC_TABLE_ASSETS[0]) \
        == f"card {CLASSIC_TABLE_ASSETS[0].filename}".encode()
    from woof.io.restart import _thompson_table_identity
    identity = _thompson_table_identity(root)
    assert identity["table_set"] == CARD_TABLE_SET_ID
    assert [row["sha256"] for row in identity["assets"]] == [asset.sha256 for asset in card]
    # A second run finds them and makes nothing.
    assert Path(table_assets.require_thompson_tables()) == root and builds == ["wrf_461"]


def test_a_strict_run_downloads_wrf_s_files_and_never_reads_the_card_s(fresh_machine, monkeypatch):
    _, packaged, _, builds, downloads = fresh_machine
    table_assets.require_thompson_tables()           # fast: the card's set is made
    monkeypatch.setenv(numerics.ENV, "strict")
    assert Path(physics_compat.thompson_table_root()) == packaged
    with pytest.raises(table_assets.MissingTableAssets):
        table_assets.require_thompson_tables()
    assert builds == ["wrf_461"] and len(downloads) == 1


def test_wrf_s_own_files_are_read_wherever_they_are(fresh_machine):
    table_assets.require_thompson_tables()
    staged = physics_compat.user_thompson_table_root()
    staged.mkdir(parents=True)
    for asset in CLASSIC_TABLE_ASSETS:
        (staged / asset.filename).write_bytes(b"")
    assert Path(physics_compat.thompson_table_root()) == staged
    assert classic_identity(staged) == (CLASSIC_TABLE_ASSETS, TABLE_SET_ID)


def test_a_card_that_makes_other_bytes_falls_back_to_the_download(fresh_machine, monkeypatch):
    _, _, _, _, downloads = fresh_machine

    def other_bytes(name, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        for asset in CLASSIC_TABLE_ASSETS:
            (Path(folder) / asset.filename).write_bytes(b"other")
        return None

    monkeypatch.setattr("woof.table_kernels.build_in_child", other_bytes)
    with pytest.raises(table_assets.MissingTableAssets):
        table_assets.require_thompson_tables()
    assert len(downloads) == 1
    card_root = physics_compat.card_thompson_table_root()
    assert not (card_root / thompson_contract.CARD_TABLE_MARKER).exists()


@pytest.mark.parametrize("version", sorted(thompson_contract.TABLE_SETS_BY_VERSION))
@pytest.mark.parametrize("marked", [True, False])
def test_the_upload_expects_the_set_the_folder_holds(tmp_path, monkeypatch, version, marked):
    """THE BREAKAGE THIS PREVENTS (3.0.20 before release): the card made its set, the loader took it, and the upload held it to
    WRF's pins: "Thompson table-set asset identity is not canonical" at the first cloud step of every fresh install."""
    import numpy as np
    from woof.core import thompson_runtime
    if marked:
        (tmp_path / thompson_contract.CARD_TABLE_MARKER).write_text("{}")
    pins = thompson_contract.TABLE_SETS_BY_VERSION[version][1]
    seen = {}
    monkeypatch.setattr(thompson_runtime, "load_validated_classic_tables", lambda root, version: None)
    monkeypatch.setattr(thompson_runtime, "_upload_table_set", lambda table_set, backend, **kw: seen.update(kw))
    thompson_runtime.load_classic_device_tables(tmp_path, backend=np, cache=False, version=version)
    names = {asset.filename: asset for asset in thompson_contract.CARD_TABLE_ASSETS}
    expect = tuple(names[a.filename] if marked and a in CLASSIC_TABLE_ASSETS else a for a in pins)
    assert seen["expected_assets"] == expect and (version != "wrf_461" or (expect != pins) == marked)


@requires_gpu
def test_the_card_makes_the_pinned_card_set_within_round_off_of_wrf_s(tmp_path, monkeypatch):
    """On a card: the real set, its pins, the mp=28 activation table beside it, and how far it is from WRF's."""
    import numpy as np

    wrf_root = Path(physics_compat.thompson_table_root())
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setenv(numerics.ENV, "fast")
    monkeypatch.setattr(numerics, "_mode", None)
    gaps = [*CLASSIC_TABLE_ASSETS, *AEROSOL_TABLE_ASSETS]
    assert table_assets.make_classic_tables_on_card(gaps) is None
    root = physics_compat.card_thompson_table_root()
    tables = thompson_contract.load_validated_classic_tables(root)
    assert tables.assets == thompson_contract.CARD_TABLE_ASSETS
    from woof.core.thompson_runtime import load_classic_device_tables
    assert load_classic_device_tables(root, cache=False).roundtrip_verified    # what a run's first cloud step reads
    assert (root / AEROSOL_TABLE_ASSETS[0].filename).is_file()
    thompson_contract.validate_table_assets(root, AEROSOL_TABLE_ASSETS)
    if all((wrf_root / asset.filename).is_file() for asset in CLASSIC_TABLE_ASSETS):
        wrf = thompson_contract.load_validated_classic_tables(wrf_root)
        assert wrf.arrays.keys() == tables.arrays.keys()
        for name, made in tables.arrays.items():
            theirs = wrf.arrays[name]
            scale = np.maximum(np.abs(made), np.abs(theirs))
            gap = np.abs(made - theirs)
            assert (gap <= 2e-14 * scale).all(), name


@pytest.mark.parametrize("version, wanted", [
    ("wrf_39_noaa", [*AEROSOL_TABLE_ASSETS]),                          # HRRR's, the mp=28 suites' default
    ("wrf_461", [*CLASSIC_TABLE_ASSETS, *AEROSOL_TABLE_ASSETS]),       # WRF 4.6.1's own
])
def test_the_prepare_stage_asks_for_the_classic_set_only_where_it_is_read(monkeypatch, version, wanted):
    """`woof go`'s prepare stage asks what the authority stage asks (4314e1d38d).

    It asked for the classic set for every mp=28 run: a fresh home's first 3 km HRRR forecast had the
    set made on the card, then found no activation table in the card's folder, and go stopped at prepare.
    """
    from types import SimpleNamespace

    from tools import prepare_hrrr_wrf as prepare

    asked = []
    monkeypatch.setattr(table_assets, "require_thompson_tables",
                        lambda assets=CLASSIC_TABLE_ASSETS, **_: asked.append(list(assets)))
    prepare._require_microphysics_tables(SimpleNamespace(mp_physics=28, thompson_version=version))
    assert asked == [wanted]


def test_the_card_s_set_has_the_activation_table_beside_it_when_the_package_holds_one(fresh_machine, monkeypatch):
    """A packaged root that holds CCN_ACTIVATE.BIN and not the classic set (every wheel): the run that has the
    classic set made on the card reads the activation table from the card's folder, so it is put there too."""
    _, packaged, _, builds, downloads = fresh_machine
    data = b"activation"
    activation = TableAsset(AEROSOL_TABLE_ASSETS[0].filename, len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr("woof.core.thompson_aerosol_contract.AEROSOL_TABLE_ASSETS", (activation,))
    monkeypatch.setattr(table_assets, "_first_use_staged_assets",
                        lambda: {*CLASSIC_TABLE_ASSETS, activation})
    (packaged / activation.filename).write_bytes(data)
    # The copy's pin is read here, not by the Rust fetcher (a checkout without its build has none).
    monkeypatch.setattr(table_assets, "_table_hash", lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest())
    root = Path(table_assets.require_thompson_tables(assets=(*CLASSIC_TABLE_ASSETS, activation)))
    assert root == physics_compat.card_thompson_table_root()
    assert (root / activation.filename).read_bytes() == data
    assert builds == ["wrf_461"] and downloads == []

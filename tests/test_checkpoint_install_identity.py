"""A checkpoint's identity names what a run read, never where woof is installed.

Breakage it prevents (found by the 3.0.16 fold check): the input catalog named
each packaged table (KF lookup, RRTMGP, Noah tables) by the absolute path it was
read from, inside the folder woof was installed in.  The catalog is hashed into
the experiment fingerprint every checkpoint carries, so an ERA5 run begun under
one install was refused at its resume under any other -- a second venv, another
machine, a box -- as "written for a different run".
"""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import json
import os
import shutil
from types import SimpleNamespace

import pytest

from woof import data_assets
from woof.core.model import experiment_fingerprint
from woof.ingest import preflight
from woof.ingest.preflight import build_input_catalog
from test_ingest_preflight import synthetic_case  # noqa: F401  (fixture)


def _install(root, relatives):
    """The packaged tables laid out under another install's folder, byte for byte.

    Hard links where the filesystem allows (a symbolic link would resolve back
    to the real install and hide the defect), copies otherwise."""
    for relative in relatives:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        source = data_assets.data_path(relative)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    return root


def _catalogs_under_two_installs(case, tmp_path, monkeypatch):
    start = case.exp.start_time
    case.install((start, start + timedelta(minutes=90)))
    relatives = list(preflight._table_asset_map(case.data))
    built = []
    for name in ("venv-one", "venv-two"):
        root = _install(tmp_path / name / "site-packages" / "woof" / "data",
                        relatives)
        monkeypatch.setattr(data_assets, "data_path",
                            lambda relative, root=root: root / relative)
        built.append((root, build_input_catalog(case.data)))
    return relatives, built


def test_packaged_tables_are_named_by_package_path_not_install_folder(
        synthetic_case, tmp_path, monkeypatch):
    relatives, ((one_root, one), (two_root, two)) = \
        _catalogs_under_two_installs(synthetic_case, tmp_path, monkeypatch)
    assert one.fingerprint == two.fingerprint
    assert dict(one.run_provenance) == dict(two.run_provenance)
    assert (experiment_fingerprint(synthetic_case.exp, one)
            == experiment_fingerprint(synthetic_case.exp, two))
    recorded = json.dumps(dict(one.run_provenance), default=str)
    assert "venv-one" not in recorded and str(one_root) not in recorded
    tables = {item.path.as_posix(): item for item in one.files
              if item.role == "bundled_table"}
    assert set(tables) == {f"woof/data/{relative}" for relative in relatives}
    # The bytes still bind: each table's SHA-256 is the packaged file's.
    for relative in relatives:
        assert (tables[f"woof/data/{relative}"].sha256
                == preflight._sha256(one_root / relative))


def test_geog_indexes_are_named_inside_the_geog_tree_not_where_it_sits(
        synthetic_case, tmp_path):
    """The GEOG tree is staged in each machine's data home by default, so its
    absolute path differs between installs exactly as the package folder does."""
    case = synthetic_case
    start = case.exp.start_time
    case.install((start, start + timedelta(minutes=90)))
    here = build_input_catalog(case.data)
    moved = tmp_path / "another-home" / ".local" / "share" / "woof" / "WPS_GEOG"
    shutil.copytree(case.data.geog_root, moved)
    there = build_input_catalog(replace(case.data, geog_root=moved))
    assert here.fingerprint == there.fingerprint
    assert (experiment_fingerprint(case.exp, here)
            == experiment_fingerprint(case.exp, there))
    indexes = [item for item in there.files if item.role == "geog_index"]
    assert indexes
    for item in indexes:   # a dataset may sit below the root (soilgrids/texture_top)
        assert item.path.as_posix() == "WPS_GEOG/" + item.location.relative_to(
            moved.resolve()).as_posix()
    assert "another-home" not in json.dumps(dict(there.run_provenance),
                                            default=str)
    # The static builder still finds the tree the run declared.
    from woof.static.build import geog_selection_from_catalog
    assert geog_selection_from_catalog(there, 1).root == moved


def test_a_table_whose_bytes_differ_still_moves_the_fingerprint(
        synthetic_case, tmp_path, monkeypatch):
    relatives, ((one_root, one), (two_root, _two)) = \
        _catalogs_under_two_installs(synthetic_case, tmp_path, monkeypatch)
    edited = two_root / relatives[-1]
    edited.unlink()   # a link to the packaged file: never write through it
    edited.write_bytes((one_root / relatives[-1]).read_bytes() + b"\n")
    three = build_input_catalog(synthetic_case.data)
    assert three.fingerprint != one.fingerprint


def test_a_checkpoint_an_earlier_build_wrote_here_still_matches(
        synthetic_case, tmp_path, monkeypatch):
    """Builds before 3.0.17 hashed the absolute paths; the digest they wrote is
    rebuilt for the install that is running, and only for that one."""
    from woof.core.model import install_bound_fingerprints
    _relatives, ((one_root, one), (two_root, two)) = \
        _catalogs_under_two_installs(synthetic_case, tmp_path, monkeypatch)
    exp = synthetic_case.exp

    def as_written_before(catalog, root):
        # The record 3.0.16 made: every packaged table and GEOG index under
        # the absolute path it was read from.
        def old(item):
            if item.role == "bundled_table":
                return preflight._catalog_file(
                    item.role, root / str(item.path)[len("woof/data/"):])
            if item.role == "geog_index":
                return preflight._catalog_file(
                    item.role, item.location, provenance=item.provenance)
            return item
        files = tuple(old(item) for item in catalog.files)
        assert not any(item.location for item in files)
        return experiment_fingerprint(exp, replace(catalog, files=files))

    written_here = as_written_before(two, two_root)
    written_elsewhere = as_written_before(one, one_root)
    assert written_here != written_elsewhere
    live = experiment_fingerprint(exp, two)   # the running install is venv-two
    assert live not in (written_here, written_elsewhere)
    assert install_bound_fingerprints(live) == {written_here}


def test_a_catalog_that_names_no_installed_file_has_no_earlier_digest(
        synthetic_case, tmp_path, monkeypatch):
    from woof.core.model import install_bound_fingerprints
    _relatives, ((_root, one), _two) = \
        _catalogs_under_two_installs(synthetic_case, tmp_path, monkeypatch)
    bare = replace(one, files=tuple(item for item in one.files
                                    if item.location is None))
    assert {item.role for item in one.files} - {item.role for item in bare.files} \
        == {"bundled_table", "geog_index"}
    assert bare.install_bound_run_provenance() is None
    digest = experiment_fingerprint(synthetic_case.exp, bare)
    assert install_bound_fingerprints(digest) == frozenset()
    # A catalog-like object without the method (another route) adds nothing.
    other = SimpleNamespace(run_provenance=bare.run_provenance)
    assert install_bound_fingerprints(
        experiment_fingerprint(synthetic_case.exp, other)) == frozenset()


def _refusal(header, monkeypatch, *, live_holds_tables=True):
    from woof.io import restart
    # A live run whose identity holds packaged tables (the case-data route),
    # with no named components and no live configuration to compare with:
    # the reason rests on the checkpoint's own record.
    earlier = frozenset({"1" * 64}) if live_holds_tables else frozenset()
    monkeypatch.setattr(restart, "install_bound_fingerprints",
                        lambda fingerprint: earlier, raising=False)
    return restart.tree_fingerprint_mismatch_reason(
        1, header, SimpleNamespace(nodes_by_grid_id={},
                                   experiment_fingerprint="0" * 64))


@pytest.mark.parametrize("version", ["3.0.16", "3.0.9", "2.9.7"])
def test_an_earlier_checkpoint_from_another_install_is_refused_with_the_reason(
        version, monkeypatch):
    from woof.io.restart import INSTALL_BOUND_RESTART_NOTICE
    reason = _refusal({"producer": {"version": version}, "config": {}},
                      monkeypatch)
    assert INSTALL_BOUND_RESTART_NOTICE.format(version=version) in reason
    # The terminal shows a refusal's first 240 characters.
    assert reason.index("install that wrote it") < 240


@pytest.mark.parametrize("header,live_holds_tables", [
    ({"producer": {"version": "3.0.17"}, "config": {}}, True),
    ({"producer": {"version": "3.1.0"}, "config": {}}, True),
    ({"config": {}}, True),
    ({"producer": "not a mapping"}, True),
    # A route whose identity holds no packaged table never bound an install.
    ({"producer": {"version": "3.0.16"}, "config": {}}, False),
])
def test_no_install_notice_where_no_install_was_bound(
        header, live_holds_tables, monkeypatch):
    reason = _refusal(header, monkeypatch, live_holds_tables=live_holds_tables)
    assert "installed in (fixed in 3.0.17)" not in reason
    assert "a checkpoint resumes only into the run that wrote it" in reason

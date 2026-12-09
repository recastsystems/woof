"""``GPUWM_MODEL_LABEL`` / ``WOOF_MODEL_VERSION``: a driver names the run it drove on every map.

The breakage (hex 0.7.6 walk, 8 Dec 2026): a nest added to a hex run (``woof hex add-nest``)
drew maps saying ``WOOF`` and ``source: WOOF 3.0.13`` beside a parent whose maps said ``hex``
and ``source: Hex forecast``.  The add-nest door sets both for its ``woof sim``; the frames
carry them, ``rw_wrfbatch`` prints the label as the model token and ``source_label_for`` prints
``label version`` as the source line.  Unset, nothing changes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from woof import render, runtime
from woof.io import wrfout


@pytest.fixture
def bare_attrs(monkeypatch):
    monkeypatch.setattr(wrfout, "wrf_global_attrs", lambda *args, **kwargs: {"GRID_ID": 1})
    monkeypatch.setattr(wrfout, "initial_condition_global_attrs", lambda *args, **kwargs: {})

    def attrs(grid_id=None):
        domain = None
        if grid_id is not None:
            domain = SimpleNamespace(grid_id=grid_id, parent_id=1, i_parent_start=1, j_parent_start=1,
                                     parent_grid_ratio=3, run=SimpleNamespace(grid_id=grid_id, dt=6.0))
        return runtime._global_wrf_attrs(object(), runtime.datetime(2026, 12, 8, 17), domain=domain)

    return attrs


def test_unset_writes_nothing(monkeypatch, bare_attrs):
    monkeypatch.delenv(runtime.MODEL_LABEL_ENV, raising=False)
    monkeypatch.delenv(runtime.MODEL_VERSION_ENV, raising=False)
    for grid_id in (None, 1, 2):
        written = bare_attrs(grid_id)
        assert runtime.MODEL_LABEL_ATTR not in written
        assert runtime.MODEL_VERSION_ATTR not in written


def test_every_domain_of_the_run_carries_the_driver_label(monkeypatch, bare_attrs):
    monkeypatch.setenv(runtime.MODEL_LABEL_ENV, "  Hex   nest ")
    monkeypatch.setenv(runtime.MODEL_VERSION_ENV, "0.7.6")
    for grid_id in (None, 1, 2):
        written = bare_attrs(grid_id)
        assert written[runtime.MODEL_LABEL_ATTR] == "Hex nest"
        assert written[runtime.MODEL_VERSION_ATTR] == "0.7.6"
    # the renderers' own attribute names, so both read what the writer wrote
    assert runtime.MODEL_LABEL_ATTR == render.MODEL_LABEL_ATTRIBUTE == "GPUWM_MODEL_LABEL"
    assert runtime.MODEL_VERSION_ATTR == render.MODEL_VERSION_ATTRIBUTE == "WOOF_MODEL_VERSION"


def test_a_label_without_a_version_is_written_alone(monkeypatch):
    monkeypatch.setenv(runtime.MODEL_LABEL_ENV, "Hex nest")
    monkeypatch.delenv(runtime.MODEL_VERSION_ENV, raising=False)
    assert runtime.model_label_attrs() == {"GPUWM_MODEL_LABEL": "Hex nest"}


@pytest.mark.parametrize("label, version, match", [
    ("a|b", "", "GPUWM_MODEL_LABEL"),
    ("x" * 33, "", "GPUWM_MODEL_LABEL"),
    ("nest\x07", "", "GPUWM_MODEL_LABEL"),
    ("Hex nest", "0.7|6", "WOOF_MODEL_VERSION"),
    ("", "0.7.6", "WOOF_MODEL_VERSION"),
])
def test_a_label_the_map_cannot_print_is_refused(monkeypatch, label, version, match):
    monkeypatch.setenv(runtime.MODEL_LABEL_ENV, label)
    monkeypatch.setenv(runtime.MODEL_VERSION_ENV, version)
    with pytest.raises(ValueError, match=match):
        runtime.model_label_attrs()


def test_the_source_line_names_the_driver_from_the_frame(monkeypatch, tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    monkeypatch.setenv(runtime.MODEL_LABEL_ENV, "Hex nest")
    monkeypatch.setenv(runtime.MODEL_VERSION_ENV, "0.7.6")
    framed = tmp_path / "wrfout_d01_2026-12-08_18_00_00"
    plain = tmp_path / "wrfout_d01_2026-12-08_19_00_00"
    with netCDF4.Dataset(framed, "w") as ds:
        ds.setncatts(runtime.model_label_attrs())
    with netCDF4.Dataset(plain, "w") as ds:
        ds.setncattr("GRID_ID", 1)
    assert render.source_label_for(framed) == "Hex nest 0.7.6"
    # a frame no driver named keeps the engine's own label, the version that is executing
    assert render.source_label_for(plain) == render.default_source_label()
    assert render.default_source_label().startswith(render.DEFAULT_SOURCE_LABEL)

"""GFS v17 Noah-MP with another option set (experimental, opt-in): the forward runs it, the derivative refuses it.

THE BREAKAGE EACH TEST PREVENTS.  Up to 3.0.16 ``NoahmpGFS`` refused every option set but GFS v17's, naming no
breakage of the forward: the only thing built for one set is the tangent-linear and adjoint.  These tests hold the
refusal where it belongs (the derivative, by name), keep the forward's door open for every value the kernel has a
branch for, and refuse by name the values the GFS driver cannot run (they would silently run as another option).
CPU only: nothing here needs a card.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pytest

ENV = "WOOF_GFS_V17_NOAHMP_OPTIONS"
KERNEL = Path(__file__).resolve().parents[1] / "woof" / "core" / "kernels" / "noahmp_gfs" / "noahmp_gfs_gen.cuh"


@pytest.fixture
def plain(monkeypatch):
    from woof.core import regional_speed
    for name in (ENV, "WOOF_GFS_V17_LAND_HEAT", "WOOF_GFS_V17_LAND_WATER", "GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(regional_speed, "strict_requested", lambda environ=None: False)
    return monkeypatch


def test_the_process_word_sets_the_option_set_every_forward_build_reads(plain):
    from woof.core import noahmp_gfs as N
    assert N.OPTIONS_ENV == ENV
    assert N.suite_options() == N.GFS_V17_OPTIONS
    plain.setenv(ENV, "CRS=1, run=3 SFC=1")
    got = N.suite_options()
    assert (got["CRS"], got["RUN"], got["SFC"]) == (1, 3, 1)
    rest = ("CRS", "RUN", "SFC")
    assert {k: v for k, v in got.items() if k not in rest} == \
        {k: v for k, v in N.GFS_V17_OPTIONS.items() if k not in rest}
    assert not N.is_gfs_v17_set(got)
    plain.setenv(ENV, "")
    assert N.suite_options() == N.GFS_V17_OPTIONS


def test_the_python_door_sets_the_same_word(plain):
    from woof.core import noahmp_gfs as N
    got = N.use_options({"crs": 1, "RUN": 3})
    assert (got["CRS"], got["RUN"]) == (1, 3)
    assert os.environ[ENV] == "CRS=1,RUN=3"
    assert N.use_options(None) == N.GFS_V17_OPTIONS and ENV not in os.environ


@pytest.mark.parametrize("text, words", [
    ("DVEG=10", ("DVEG=10", "no branch")),
    ("SNF=0", ("SNF=0", "no branch")),
    ("RUN=5", ("RUN=5", "lateral groundwater")),
    ("SOIL=2", ("SOIL=2", "soil composition")),
    ("PEDO=2", ("PEDO=2", "pedotransfer")),
    ("CROP=1", ("CROP=1", "crop type to 0")),
    ("FOO=1", ("FOO",)),
    ("CRS", ("not WORD=integer",)),
    ("CRS=one", ("not WORD=integer",)),
    ("HEAT=0", ("WOOF_GFS_V17_LAND_HEAT",)),
    ("WATER=0", ("WOOF_GFS_V17_LAND_WATER",)),
])
def test_a_value_the_forward_cannot_run_is_refused_by_name(plain, text, words):
    from woof.core import noahmp_gfs as N
    plain.setenv(ENV, text)
    with pytest.raises(ValueError) as refusal:
        N.suite_options()
    for w in words:
        assert w in str(refusal.value)


def test_every_accepted_value_is_a_branch_of_the_kernel():
    """OPTION_VALUES is read from the kernel's own branches: each accepted value of a branched word appears in a
    test of that word (TRS's tests name its constants 1-4; DIAG 1 and 2 share the not-3 path; SOIL, PEDO and CROP
    are fixed at the one value the driver runs)."""
    from woof.core import noahmp_gfs as N
    text = KERNEL.read_text(encoding="utf-8")
    for word, values in N.OPTION_VALUES.items():
        if word in ("SOIL", "PEDO", "CROP", "HEAT", "WATER", "TRS", "DIAG"):
            continue
        seen = {int(v) for v in re.findall(rf"NMP_OPT_{word}\s*==\s*(\d+)", text)}
        assert set(values) <= seen | {N.GFS_V17_OPTIONS[word]}, (word, sorted(seen))
    for name, value in (("z0heqz0m", 1), ("chen09", 2), ("tessel", 3), ("blumel99", 4)):
        assert f"const int {name} = (int)({value});" in text
    assert "crop_type = 0;" in text                      # the driver's crop type, every column
    assert len(re.findall(r"NMP_OPT_SOIL\b", text)) == 1  # passed to the empty noahmp_options, never branched on
    assert len(re.findall(r"NMP_OPT_PEDO\b", text)) == 1


def test_the_derivative_refuses_another_option_set_by_name(plain):
    from woof.core import noahmp_gfs as N
    assert N.derivative_options() == N.GFS_V17_OPTIONS
    plain.setenv("WOOF_GFS_V17_LAND_HEAT", "0")
    assert N.derivative_options() == dict(N.GFS_V17_OPTIONS, HEAT=0)
    plain.setenv("WOOF_GFS_V17_LAND_WATER", "0")
    assert N.derivative_options() == N.SOURCE_OPTIONS
    plain.setenv(ENV, "CRS=1,RUN=3")
    with pytest.raises(N.OptionSetNotDifferentiated) as refusal:
        N.derivative_options()
    msg = str(refusal.value)
    assert "GFS v17 option set only" in msg and "CRS=1 RUN=3" in msg and ENV in msg


@pytest.mark.parametrize("module, cls", [("woof.ad.gfsv17.noahmp", "NoahmpGFSTwin"),
                                         ("woof.ad.gfsv17.noahmp_fast", "NoahmpAdFastTwin")])
def test_both_noahmp_twins_refuse_before_building(plain, module, cls):
    import importlib
    from woof.core import noahmp_gfs as N
    twin = getattr(importlib.import_module(module), cls)
    plain.setenv(ENV, "DVEG=2")
    with pytest.raises(N.OptionSetNotDifferentiated, match="DVEG=2"):
        twin()


def test_the_gfs_v17_adjoint_door_refuses_another_option_set(plain, capsys):
    from woof.ad import cli
    plain.setenv(ENV, "CRS=1")
    rc = cli._gfs_v17_door(argparse.Namespace(suite="gfs_v17", columns="unused.nc", json=None), "adjoint-test")
    out = capsys.readouterr().out
    assert rc == 2 and "GFS v17 option set only" in out and "CRS=1" in out


def test_a_run_records_the_word(plain):
    from woof.core import regional_speed
    plain.setenv(ENV, "CRS=1")
    assert regional_speed.switches_set() == {ENV: "CRS=1"}
    assert not any(ENV in item for item in regional_speed.refused_under_strict())

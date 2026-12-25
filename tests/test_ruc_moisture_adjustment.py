"""``flag_sm_adj = 1``: real.exe's way from a Noah-type soil to RUC's.

WRF's ``init_soil_3_real`` (share/module_soil_pre.F:2063-2124) scales a layer
source's soil moisture to the source's own bucket on RUC's levels and dries
the top five where the column is wetter with depth.  The arithmetic has been
in woof at max_ulp 0 since the RUC soil ingest (tests/test_ruc_soil_ingest.py),
with no way to ask for it: every configuration with the setting at 1 was
refused.  These tests hold the way there, and that a source already on RUC's
levels is never adjusted.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from woof.config import RunConfig, validate_run_config
from woof.ingest.ruc_soil import (preprocess_land_surface_soil,
                                   remap_soil_to_ruc_levels, ruc_soil_depths)
from woof.ingest.soil import HRRR_SOIL_NODE_DEPTHS_M

_ROOT = Path(__file__).resolve().parents[1]
_SHAPE = (3, 4)
_GFS_LAYERS = ("000010", "010040", "040100", "100200")
#: Wetter with depth, so the daytime factors act; a sandy loam in December.
_MOISTURE = (0.22, 0.23, 0.239, 0.234)


def _surface():
    land = np.ones(_SHAPE)
    land[:, -1] = 0.0
    return {"LANDSEA": land, "SKINTEMP": np.full(_SHAPE, 280.0),
            "SST": np.full(_SHAPE, 288.0), "XICE": np.zeros(_SHAPE),
            "SNOW": np.zeros(_SHAPE), "TMN": np.full(_SHAPE, 291.0)}


def _gfs():
    fields = _surface()
    for name, water, heat in zip(_GFS_LAYERS, _MOISTURE, (282.0, 284.0, 287.0, 290.0)):
        fields["GFS_SM" + name] = np.full(_SHAPE, water)
        fields["GFS_ST" + name] = np.full(_SHAPE, heat)
    return fields


def _hrrr():
    fields = _surface()
    nodes = len(HRRR_SOIL_NODE_DEPTHS_M)
    column = np.linspace(0.15, 0.25, nodes)[:, None, None]
    fields["SOILW"] = np.broadcast_to(column, (nodes, *_SHAPE)).copy()
    fields["SOILT"] = np.full((nodes, *_SHAPE), 284.0)
    return fields


def _bridge_or_skip():
    """The starts below pass through the CPU preprocessing library; a machine without it (the cut's record stage) skips them."""
    try:
        from woof.ingest.cpu_backend import CpuPreprocessBackend
        CpuPreprocessBackend().weighted_combination
    except (OSError, AttributeError) as error:
        pytest.skip(f"CPU preprocessing bridge not loadable: {error}")


def _start(fields, scheme=3, **kwargs):
    if scheme == 3:
        _bridge_or_skip()
        kwargs.setdefault("num_soil_layers", 9)
    return preprocess_land_surface_soil(
        fields, sf_surface_physics=scheme, soil_type=np.full(_SHAPE, 3.0),
        water_temperature_policy="wrf_compat", **kwargs)


def test_a_layer_source_takes_wrfs_adjustment_of_its_own_water():
    plain, adjusted = _start(_gfs()), _start(_gfs(), flag_sm_adj=1)
    skin = np.full(_SHAPE, 280.0)
    wrf = remap_soil_to_ruc_levels(
        source_temperature=np.full((4, *_SHAPE), 284.0),
        source_moisture=np.stack([np.full(_SHAPE, v) for v in _MOISTURE]),
        source_levels_cm=[5, 25, 70, 150], source_geometry="layers",
        skin_temperature=skin, deep_temperature=np.full(_SHAPE, 291.0),
        landmask=_surface()["LANDSEA"], num_soil_layers=9,
        moisture_adjustment=True)
    np.testing.assert_array_equal(adjusted.soil_moisture, wrf.soil_moisture)
    np.testing.assert_array_equal(adjusted.liquid_moisture, wrf.soil_moisture)
    # drier at the top, and the column's shape is WRF's: the bucket scale
    # times 0.75, 0.8, 0.85, 0.9, 0.95
    land = (slice(None), 0, 0)
    assert (adjusted.soil_moisture[land][:4] < plain.soil_moisture[land][:4]).all()
    zs, dzs = ruc_soil_depths(9)
    unadjusted = np.interp(zs, [0.05, 0.25, 0.70, 1.50], _MOISTURE)
    unadjusted[0] = 0.22 - 0.01 / 20 * 5
    unadjusted[1:3] = np.interp(zs[1:3], [0.0, 0.05], [unadjusted[0], 0.22])
    bucket = 0.1 * 0.22 + 0.2 * 0.23 + 0.7 * 0.239 + 0.234
    scale = bucket / (0.9 * float((unadjusted[:8] * dzs[:8]).sum()))
    factors = np.array([0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(adjusted.soil_moisture[land][:8],
                               unadjusted[:8] * scale * factors, rtol=2e-5)
    np.testing.assert_array_equal(adjusted.soil_moisture[:, :, -1], 1.0)
    np.testing.assert_array_equal(adjusted.soil_temperature, plain.soil_temperature)
    assert "flag_sm_adj = 1" in adjusted.land_state["moisture"]
    assert "index remap" in plain.land_state["moisture"]


def test_the_default_start_is_the_one_without_the_setting():
    for fields in (_gfs(), _hrrr()):
        default, zero = _start(fields), _start(fields, flag_sm_adj=0)
        np.testing.assert_array_equal(default.soil_moisture, zero.soil_moisture)
        assert default.land_state == zero.land_state


def test_a_source_on_rucs_own_levels_is_never_adjusted(capsys):
    plain, asked = _start(_hrrr()), _start(_hrrr(), flag_sm_adj=1)
    np.testing.assert_array_equal(asked.soil_moisture, plain.soil_moisture)
    np.testing.assert_array_equal(asked.liquid_moisture, plain.liquid_moisture)
    assert asked.land_state["flag_sm_adj"].startswith("not applied")
    assert "is not applied" in capsys.readouterr().err


def test_only_ruc_has_a_soil_start_that_reads_it():
    with pytest.raises(ValueError, match="sf_surface_physics=3"):
        _start(_gfs(), scheme=2, flag_sm_adj=1)
    base = dict(nx=6, ny=4, nz=20, dx=3000.0, dy=3000.0, ztop=12000.0,
                dt=12.0, run_seconds=0.0, time_step_sound=4, moist=True,
                sf_sfclay_physics=1, bl_pbl_physics=1)
    ruc = dict(base, sf_surface_physics=3, num_soil_layers=9)
    assert validate_run_config(RunConfig(**ruc, flag_sm_adj=1)).flag_sm_adj == 1
    with pytest.raises(ValueError, match="sf_surface_physics=3"):
        validate_run_config(RunConfig(**base, sf_surface_physics=2, flag_sm_adj=1))
    for value in (2, -1, True):
        with pytest.raises(ValueError, match="flag_sm_adj"):
            validate_run_config(RunConfig(**ruc, flag_sm_adj=value))


def test_every_soil_start_is_handed_the_setting():
    for path in ("era5_direct.py", "gfs_direct.py", "mapped_direct.py",
                 "metem_forecast.py", "runtime.py", "ingest/nest_init.py",
                 "ingest/hrrr_physics.py"):
        source = (_ROOT / "woof" / path).read_text(encoding="utf-8")
        calls = [node for node in ast.walk(ast.parse(source))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == "preprocess_land_surface_soil"]
        assert calls, path
        for call in calls:
            assert "flag_sm_adj" in {word.arg for word in call.keywords}, path

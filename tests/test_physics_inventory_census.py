"""Does the VRAM inventory name every array the physics driver allocates?

``preflight.physics_array_shapes`` is the physics half of every resident,
tile and lifecycle estimate, and it is a hand-kept list beside the
allocations it prices.  With the MYJ pair selected (``bl_pbl_physics = 2``,
``sf_sfclay_physics = 2``) it named neither TKE_MYJ/EL_MYJ nor 17 of the
Eta layer's surface planes, while ``initialize_physics`` allocated all 19:
4*C*(2*nz + 17) = 932,184,064 bytes (0.868 GiB) at 1792x1024x55 that no
estimate saw, so a run admitted with less spare than that allocated past
its estimate.

The census closes the class, not the instance.  For every surface layer,
PBL and land-surface selector the config door admits, at both PBL
cadences, ``tests/physics_allocation_census.py`` builds the real driver on
a counting NumPy stand-in for cupy in a child interpreter (no card, no
cupy needed) and reports every buffer the construction left on it.  Each
one must be in the inventory under the same name, with the same shape and
four bytes a value.  The next field a scheme adds without pricing fails
here instead of in a run.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from physics_allocation_census import admitted_cells, cell_config, cell_id

REPO = Path(__file__).resolve().parents[1]
_CHILD = Path(__file__).resolve().with_name("physics_allocation_census.py")
_CELLS = admitted_cells()


@pytest.fixture(scope="module")
def census(tmp_path_factory) -> dict[str, dict]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    # The child never imports the real cupy; hiding every device as well
    # means nothing it reaches can open one either.
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    # The stand-in launches no kernel, so it can generate no table.  The
    # census therefore runs as a fresh install does, with no generated
    # table on disk: the table check once took the stand-in for a card,
    # ran the SA-TKE-EDMF saturation-pressure generator on it and refused
    # every SATMEDMF row on the hash of memory no kernel had written,
    # while a machine that had run SATMEDMF on a card read the cached
    # table and passed.
    generated = tmp_path_factory.mktemp("generated-tables")
    env["WOOF_GENERATED_TABLE_ROOT"] = str(generated)
    done = subprocess.run(
        [sys.executable, str(_CHILD)], capture_output=True, text=True,
        env=env, cwd=str(REPO), timeout=900)
    assert done.returncode == 0, done.stderr[-4000:]
    written = sorted(str(path.relative_to(generated))
                     for path in generated.rglob("*") if path.is_file())
    assert not written, (
        "the census stand-in wrote generated tables it cannot compute: "
        f"{written}")
    return json.loads(done.stdout)


def test_the_census_sweeps_every_selector_the_door_admits():
    """The sweep is the whole selector space, not a sample of it.

    Every surface layer (bar "off", which the door admits only with no
    surface physics at all), every PBL scheme and every land-surface
    scheme the config door names must reach at least one built driver, so
    a selector that gains a driver field is census-covered the day it
    exists.
    """
    from woof.config import (LAND_SURFACE_SCHEMES, PBL_SCHEMES,
                              SURFACE_LAYER_SCHEMES)

    assert set(SURFACE_LAYER_SCHEMES) - {0} <= {c[0] for c in _CELLS}
    assert set(PBL_SCHEMES) <= {c[1] for c in _CELLS}
    assert set(LAND_SURFACE_SCHEMES) <= {c[2] for c in _CELLS}
    assert (2, 2, 2, 0.0) in _CELLS  # the MYJ pair itself


@pytest.mark.parametrize("cell", _CELLS, ids=[cell_id(c) for c in _CELLS])
def test_every_driver_array_is_in_the_vram_inventory(census, cell):
    row = census[cell_id(cell)]
    assert "error" not in row, row.get("error")
    inventory = {key: tuple(shape) for key, shape in row["inventory"].items()}
    allocated = {path: (tuple(shape), nbytes)
                 for path, (shape, nbytes) in row["allocated"].items()}

    # Noah-MP's per-identity parameter pool hangs off the driver's parameter
    # object, but it is priced as a domain-life cache with the other slab
    # caches (preflight.noahmp_lsm_cache_shapes: the full 27 x 19 category
    # rectangle at the selected options' row width, plus the lookup).  Its
    # bytes must sit inside that price; it is not a physics_array_shapes row.
    from woof.core import preflight as pf

    config = cell_config(cell)
    pool_prefix = "noahmp_params/_device_parameter_pools/"
    pooled = sum(nbytes for path, (_, nbytes) in allocated.items()
                 if path.startswith(pool_prefix))
    allocated = {path: value for path, value in allocated.items()
                 if not path.startswith(pool_prefix)}
    cache = pf.noahmp_lsm_cache_shapes(config)
    priced_pool = sum(math.prod(cache[key]) for key in (
        "noahmp_lsm/device_parameter_pool", "noahmp_lsm/device_parameter_lookup")
        if key in cache)
    assert pooled <= priced_pool, (
        f"{cell_id(cell)}: the Noah-MP parameter pool holds {pooled} B on the "
        f"card and noahmp_lsm_cache_shapes prices {priced_pool} B")

    unpriced = sorted(path for path in allocated if path not in inventory)
    assert not unpriced, (
        f"{cell_id(cell)}: initialize_physics allocates {unpriced} and "
        "preflight.physics_array_shapes does not price them")
    wrong = {path: (shape, inventory[path])
             for path, (shape, _) in allocated.items()
             if inventory[path] != shape}
    assert not wrong, f"allocated vs priced shapes differ: {wrong}"
    wide = {path: nbytes for path, (shape, nbytes) in allocated.items()
            if nbytes != 4 * math.prod(shape)}
    assert not wide, f"the inventory prices four bytes a value: {wide}"

    # The inventory groups construction does not make.  At a positive PBL
    # cadence YSU (pbl 1, the only scheme whose driver path creates
    # PhysicsDriver.last_ysu) retains its raw output from the first PBL
    # call on, so it is priced but not yet allocated.  Every other PBL
    # leaves last_ysu None, so a priced last_ysu there is a phantom.  A
    # table-described column land surface (SSiB) binds its record
    # descriptors at its first land step (PhysicsDriver
    # ._run_column_land_surface) and holds them from then on.
    from woof.core.physics_inventory import physics_retains_ysu_output
    from woof.physics_registry import column_surface_contract

    later = ("last_ysu/" if config.bl_pbl_physics == 1
             and config.bldt > 0.0 else None)
    assert physics_retains_ysu_output(config) == (later is not None)
    first_step = ("column_surface_params/records/"
                  if column_surface_contract(config.sf_surface_physics)
                  is not None else None)
    phantom = sorted(key for key in inventory if key not in allocated
                     and not (later and key.startswith(later))
                     and not (first_step and key.startswith(first_step)))
    assert not phantom, (
        f"{cell_id(cell)}: priced but never allocated: {phantom}")


@pytest.mark.parametrize(
    "cell", [c for c in _CELLS if c[3] > 0.0],
    ids=[cell_id(c) for c in _CELLS if c[3] > 0.0])
def test_only_ysu_prices_the_retained_ysu_output(cell):
    """At a positive PBL cadence only YSU is charged for ``last_ysu``.

    ``PhysicsDriver._run_ysu`` is the only path that sets ``last_ysu``;
    MYJ, MYNN, Shin-Hong and SASE leave it None.  Pricing the retained
    set for them over-counts about ten arrays, enough to refuse a run
    that fits at the margin.
    """
    from woof.core import preflight as pf

    config = cell_config(cell)
    shapes = pf.physics_array_shapes(config)
    priced = sorted(key for key in shapes if key.startswith("last_ysu/"))
    if config.bl_pbl_physics == 1:
        assert priced, f"{cell_id(cell)}: YSU's retained output is unpriced"
    else:
        assert not priced, (
            f"{cell_id(cell)}: prices YSU's retained output {priced} for a "
            "PBL scheme that never creates it")


def test_the_myj_pair_prices_its_carried_columns_and_surface_planes():
    """The reviewer's case at the reviewer's shape, without the child.

    The MYJ pair and the YSU/revised-MM5 pair allocate the same driver
    set apart from MYJ's two carried columns and the Eta layer's 16
    surface planes, so the difference between their inventories is exactly
    their 924,844,032 bytes (17 planes until Z0BASE became the shared Z0
    WRF binds, 2026-10-29).
    """
    import dataclasses

    from woof.config import RunConfig
    from woof.core import preflight as pf

    ysu = RunConfig(nx=1792, ny=1024, nz=55, dx=3000.0, dy=3000.0,
                    ztop=20000.0, dt=15.0, run_seconds=3600.0, moist=True,
                    mp_physics=8, sf_sfclay_physics=1, bl_pbl_physics=1,
                    sf_surface_physics=2)
    myj = dataclasses.replace(ysu, sf_sfclay_physics=2, bl_pbl_physics=2)
    ysu_shapes = pf.physics_array_shapes(ysu)
    myj_shapes = pf.physics_array_shapes(myj)

    added = set(myj_shapes) - set(ysu_shapes)
    assert added == {f"fields/{name}" for name in (
        "tke_myj", "el_myj", "akhs", "akms", "ch", "ct", "mixht", "pshltr",
        "q10", "qshltr", "qz0", "th10", "thz0", "tshltr", "u10e", "uz0",
        "v10e", "vz0")}
    assert not set(ysu_shapes) - set(myj_shapes)
    for name in ("tke_myj", "el_myj"):
        assert myj_shapes[f"fields/{name}"] == (55, 1024, 1792)

    def nbytes(shapes):
        return sum(4 * math.prod(shape) for shape in shapes.values())

    columns = 1792 * 1024
    assert nbytes(myj_shapes) - nbytes(ysu_shapes) == (
        4 * columns * (2 * 55 + 16)) == 924_844_032


def test_tke_edmf_held_scalars_are_priced_as_the_driver_holds_them():
    """CCPP TKE-EDMF (bl_pbl_physics = 901) at a positive bldt holds
    tke_edmf and every extra transported species as full mass-point rates
    between PBL calls.  ``physics_array_shapes`` named none of them, so a
    3 km CONUS domain (1799 x 1059 x 50) carried 381 MB per held scalar that
    no estimate saw.  The driver reads the names off the state; preflight
    reads them off the config; the child builds the real state for every
    microphysics scheme the door admits beside this PBL and both must agree.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    done = subprocess.run(
        [sys.executable, str(_CHILD), "--satmedmf-held"], capture_output=True,
        text=True, env=env, cwd=str(REPO), timeout=900)
    assert done.returncode == 0, done.stderr[-4000:]
    report = json.loads(done.stdout)
    assert {"6", "8", "10", "95"} <= set(report), sorted(report)
    errors = {mp: row["error"] for mp, row in report.items() if "error" in row}
    assert not errors, errors
    differ = {mp: row for mp, row in report.items()
              if row["driver"] != row["config"]}
    assert not differ, differ
    assert all("tke_edmf" in row["config"] for row in report.values())
    assert report["6"]["config"] == ["qg", "qs", "tke_edmf"]


def test_an_eclipse_window_prices_what_the_eclipse_binds_and_no_other_does():
    """Inside a table eclipse the shortwave driver holds the eclipse geometry
    (coordinates, obscuration, mask) from attachment and, from the first
    radiation call, a clear-sky copy of every shortwave plane and of the
    shortwave heating rate.  The estimate priced five planes for every run
    with ``ra_sw_eclipse`` set, eclipse or not, and none of the copies: at
    1799 x 1059 x 50 an eclipse run allocated one unpriced 381 MB heating
    copy plus its planes, and every other run was charged five planes it
    never allocated.  Outside the window (the main census, 2020-06-01) the
    inventory must carry no eclipse rows at all; inside it, every array the
    bound driver holds."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    done = subprocess.run(
        [sys.executable, str(_CHILD), "--eclipse"], capture_output=True,
        text=True, env=env, cwd=str(REPO), timeout=900)
    assert done.returncode == 0, done.stderr[-4000:]
    report = json.loads(done.stdout)
    assert len(report) == 2
    for name, row in report.items():
        assert "error" not in row, (name, row.get("error"))
        assert row["eclipse_window"] is True
        inventory = {key: tuple(shape) for key, shape in row["inventory"].items()}
        allocated = {path: tuple(shape) for path, (shape, _) in row["allocated"].items()}
        assert "fields/eclipse_clear_heating" in allocated
        unpriced = sorted(path for path in allocated if path not in inventory)
        assert not unpriced, (name, unpriced)
        wrong = {path: (shape, inventory[path]) for path, shape in allocated.items()
                 if inventory[path] != shape}
        assert not wrong, (name, wrong)
        phantom = sorted(key for key in inventory if key not in allocated)
        assert not phantom, (name, phantom)

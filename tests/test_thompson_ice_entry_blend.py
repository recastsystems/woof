"""thompson.ice_entry_blend: the opt-in continuous ice-number entry (EXPERIMENTAL, off by default).

WRF v4.6.1 Thompson gives ice with mass and no number 5-micron crystals (:1855-1858) and
ice with any number above R2 the 300-micron clamp (:1865-1869).  Advection leaves the
number as a rounding residue (0 in one run, 1e-6..1e-2 per kg in a run perturbed by 1e-6),
so on the captured cells of a real 3 km storm (tests/data/thompson_ice_entry_cells.json)
the default cold source freezes up to 2 g/kg of rain in one run and not in the other.
The default keeps WRF's behaviour byte for byte; the opt-in keeps the member within a
bounded multiple of its input difference.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import requires_gpu

FIXTURE = Path(__file__).with_name("data") / "thompson_ice_entry_cells.json"
NAME = "thompson.ice_entry_blend"


def _thompson_text():
    import woof.core.kernels as kernels
    return (Path(kernels.__file__).parent / "thompson.cu").read_text(encoding="utf-8")


def test_row_is_a_transform_whose_default_leaves_the_unit_untouched():
    from woof import physics_params as pp
    from woof.core import thompson_smooth_entry as tse
    pp.reset_for_tests()
    row = pp.registry()[NAME]
    assert row.kind == "kernel-transform" and row.default == 0.0
    assert dict(row.requires) == {"mp_physics": (8, 28)}
    text = _thompson_text()
    assert [text.count(site.anchor) for site in row.sites if site.module == "thompson"] == [c for u, _, c, _ in tse.SITES if u == "thompson"]
    assert pp.edit_kernel_source("thompson", text) is text       # no set: same object
    try:
        pp.declare(pp.make_set("blend", {NAME: 1.0}), source="test")
        edited = pp.edit_kernel_source("thompson", text)
        assert edited.startswith(tse.HELPER)
        assert edited.count("thompson_smooth_ice_entry(") == 4    # helper + 3 sites
        assert all(site.anchor not in edited for site in row.sites)
        assert pp.edit_kernel_source("thompson_classic", "x") == "x"
    finally:
        pp.reset_for_tests()


def test_routes_that_would_not_apply_it_refuse():
    from woof import physics_params as pp
    from woof.core.thompson_smooth_entry import refuse_in_strict_mode
    pp.reset_for_tests()
    refuse_in_strict_mode()                                        # no set: nothing to refuse
    try:
        pset = pp.make_set("blend", {NAME: 1.0})
        with pytest.raises(pp.PhysicsParamsError, match="no domain runs that scheme"):
            pp.check_schemes(pset, [SimpleNamespace(mp_physics=38)], source="test")
        pp.check_schemes(pset, [SimpleNamespace(mp_physics=8)], source="test")
        pp.declare(pset, source="test")
        with pytest.raises(pp.PhysicsParamsError, match="never acted"):
            refuse_in_strict_mode()
    finally:
        pp.reset_for_tests()


_RUN = r"""
import json, sys
import numpy as np, cupy as cp
from woof import physics_params as pp
from woof.physics_compat import thompson_table_root
from woof.core.thompson import launch_frozen_vapor_network_from_owner
from woof.core.thompson_runtime import load_classic_device_tables
fixture = json.load(open(sys.argv[1]))
if sys.argv[2] != "0":
    pp.declare(pp.make_set("blend", {"thompson.ice_entry_blend": float(sys.argv[2])}), source="test")
owner = load_classic_device_tables(thompson_table_root())
names = fixture["fields"]
out = {}
for run, column in (("control", 0), ("member", 1)):
    arrays = {n: cp.asarray(np.array([[[c[n][column] for c in fixture["cells"]]]], np.float32))
              for n in names}
    launch_frozen_vapor_network_from_owner(
        arrays["qi"], arrays["ni"], arrays["qs"], arrays["qg"], arrays["qr"], arrays["nr"],
        arrays["temperature"], arrays["pressure"], arrays["qv"], owner, fixture["dt"],
        qc=arrays["qc"], graupel_number_shadow=arrays["graupel_number_shadow"],
        snow_velocity_boost=arrays["snow_velocity_boost"])
    out[run] = {n: [float(x) for x in arrays[n].get().ravel()] for n in names}
print(json.dumps(out))
"""


def _run(blend):
    env = dict(os.environ)
    env.pop("WOOF_PHYSICS_PARAMS", None)
    done = subprocess.run([sys.executable, "-c", _RUN, str(FIXTURE), str(blend)],
                          capture_output=True, text=True, env=env, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


#: Output fields the cold source writes, with the floor below which a value is "none".
_FLOORS = {"qi": 1e-12, "qs": 1e-12, "qg": 1e-12, "qr": 1e-12, "qv": 1e-12,
           "ni": 1e-3, "nr": 1e-3}


def _switch_cells(fixture):
    """Cells where the ice-number residue straddles R2: no number in one run, some in the other.

    The other captured cells changed through other rounding-decided thresholds of the
    scheme (rain below HGFR frozen at once, the decade index of the ice tables), which
    this opt-in does not touch."""
    return [k for k, cell in enumerate(fixture["cells"])
            if min(cell["ni"][:2]) <= 1.0e-6 < max(cell["ni"][:2])]


def _worst(out, cells):
    """Largest |member - control| / max(|control|, |member|, floor) over cells and fields."""
    worst = (0.0, None)
    for name, floor in _FLOORS.items():
        for k in cells:
            a, b = out["control"][name][k], out["member"][name][k]
            rel = abs(b - a) / max(abs(a), abs(b), floor)
            worst = max(worst, (rel, (name, k)))
    return worst


@pytest.mark.gpu
@requires_gpu
def test_default_keeps_wrf_switch_and_blend_bounds_the_member():
    import cupy  # noqa: F401  (a card test: the cells run on the device, in a child process)
    fixture = json.loads(FIXTURE.read_text())
    default = _run(0)
    # The default is WRF's: the captured outputs come back (to the card's rounding),
    # and the member's rain differs from the control's by O(1) where ni crosses R2.
    for name in ("qr", "qg", "qi", "nr"):
        for k, cell in enumerate(fixture["cells"]):
            for run, column in (("control", 2), ("member", 3)):
                want = cell[name][column]
                got = default[run][name][k]
                assert abs(got - want) <= 1e-4 * abs(want) + 1e-12, (name, cell["cell"], run)
    cells = _switch_cells(fixture)
    assert len(cells) >= 15
    rel, where = _worst(default, cells)
    print(f"default: {len(cells)} switch cells, worst {rel:.3g} at {where}")
    assert rel > 0.5, (rel, where)
    # The opt-in: on the same cells the member stays within 1e-2 of the control in
    # every field (measured 26 Nov 2026 on sm_120: 7.1e-3, ice nearly all sublimated
    # in one step, where float32 cancellation amplifies the 1e-7 input differences;
    # the default's worst there is 1.0).
    rel, where = _worst(_run(1.0), cells)
    print(f"blend 1: worst {rel:.3g} at {where}")
    assert rel < 1e-2, (rel, where)


_COMPILE = r"""
from woof import physics_params as pp
from woof.core import kernels
from woof.core.thompson_aerosol_launch import WRF39_DEFINES
pp.declare(pp.make_set("blend", {"thompson.ice_entry_blend": 1.0}), source="test")
for name in ("thompson", "thompson_aerosol_cold", "thompson_aerosol_sed"):
    assert "thompson_smooth_ice_entry(" in kernels.module_source(name), name
    kernels.load_module(name)
    if name != "thompson":
        kernels.load_module_int_defines(name, WRF39_DEFINES)
print("compiled")
"""


@pytest.mark.gpu
@requires_gpu
def test_every_edited_unit_and_generation_compiles():
    import cupy  # noqa: F401  (a card test: the cells run on the device, in a child process)
    env = dict(os.environ)
    env.pop("WOOF_PHYSICS_PARAMS", None)
    done = subprocess.run([sys.executable, "-c", _COMPILE], capture_output=True,
                          text=True, env=env, timeout=1800)
    assert done.returncode == 0 and "compiled" in done.stdout, done.stderr[-3000:]
